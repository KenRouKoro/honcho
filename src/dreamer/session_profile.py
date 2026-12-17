"""场地描述压缩（session profile）。

peer 有两层记忆（`peer_card` 稳定标记 + `peer_profile` 长期叙事），而 **session 一层都没有**——
只有每 20/60 条消息重写一次的 `summary`（流水，不是描述）。这个模块补的就是那一层：
把"这是什么地方"压成一份稳定文本，存进 `Session.internal_metadata`。

四个设计要点（doc/memory_layer_decision.md §23、§25）：

1. **触发跟着 `summary` 走，不跟 dream。** summary 是**按 session 节流**的现成载体；
   dream 是按 `(observer, observed)` collection 调的，一个群 N 个成员就有 N 个 collection，
   挂 dream 会让同一个群的描述被写 N 遍、内容互相打架（§25.2）。
2. **数字由代码算，叙事由模型写。** 成员/潜水/常驻的数目从
   `crud.get_session_stats` 来，逐字塞进提示词并要求原样引用——模型不数人头（§25.3）。
3. **潜水者只能来自客户端名册。** Honcho 的 peer 是发言驱动创建的，
   从未发言的人**没有任何对象**；没有名册时宁可不写这个数字，也不写 0（§23.4）。
4. **稳定优先于新鲜。** 分节固定、刷新频率刻意低于 summary（默认 200 条消息一次），
   这样它才能进提示词的静态前缀、被 prompt cache 复用。
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from inspect import cleandoc as c
from typing import Any
from zoneinfo import ZoneInfo

from nanoid import generate as generate_nanoid
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models, schemas
from src.config import settings
from src.dependencies import tracked_db
from src.exceptions import ResourceNotFoundException
from src.llm import honcho_llm_call
from src.llm.types import LLMTelemetryContext
from src.telemetry.events.llm import CallPurpose
from src.telemetry.logging import accumulate_metric
from src.utils.formatting import utc_now_iso

logger = logging.getLogger(__name__)

# Cold-start message threshold for generating the first session profile when no
# previous profile exists yet (no longer waiting for seq % MIN_MESSAGES_BETWEEN == 0).
SESSION_PROFILE_COLD_START_MIN_MESSAGES = 30


def _format_local_date(dt: datetime) -> str:
    """Format a datetime as ``YYYY-MM-DD`` in ``settings.REPRESENTATION.TIMEZONE``."""
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    try:
        local = aware.astimezone(ZoneInfo(settings.REPRESENTATION.TIMEZONE))
    except Exception:
        local = aware.astimezone(UTC)
    return local.strftime("%Y-%m-%d")


def _ignored_observed_clauses() -> list[Any]:
    """SQL clauses excluding ``observed`` peers matching ignored prefixes."""
    return [
        ~models.Document.observed.startswith(prefix)
        for prefix in settings.DERIVER.IGNORED_OBSERVED_PREFIXES
        if prefix
    ]


# 描述正文的固定分节。
#
# 与 peer profile 的分节**互补**：那边写"这个人是谁"，这边写"这是什么地方"。
# 固定分节是为了字节级稳定（§18.4 的半静态带）——同一批原料压两次结构一致，
# 才能当提示词前缀被缓存。
SESSION_PROFILE_SECTIONS: tuple[tuple[str, str], ...] = (
    (
        "这是什么地方",
        "场地的性质与用途：这群人为什么聚在这里、围绕什么。只写对话能支持的部分。",
    ),
    ("氛围与规矩", "日常气氛、说话风格、明说过的或反复出现的规矩与禁忌。"),
    ("话题域", "长期反复出现的话题。只写反复出现的，一次性的话题不要写。"),
    ("黑话与内部梗", "群内特有的说法、梗、称呼方式、圈内缩写。"),
    (
        "成员构成",
        "成员的角色与构成。**必须逐字引用 <session_stats> 里的数字**，不要自己估。",
    ),
)


def _format_section_spec() -> str:
    return "\n".join(f"## {name}\n{desc}" for name, desc in SESSION_PROFILE_SECTIONS)


def session_profile_prompt(
    *,
    observations_text: str,
    observation_count: int,
    stats_text: str,
    max_tokens: int,
    today: str,
    previous_profile_text: str | None = None,
    sampled: bool = False,
) -> str:
    """构造场地描述的压缩提示词。

    Args:
        observations_text: 该 session 的 explicit 观察（时间正序）
        observation_count: 参与压缩的观察条数
        stats_text: `crud.stats_block` 渲染好的统计块（**代码算的**）
        max_tokens: 正文输出上限
        today: 当前日期（ISO date）。观察只有日期，没有"现在"就判不了时效
        previous_profile_text: 仅在原料被截断时提供
        sampled: 原料是**整段历史的等距抽样**（首次压缩）。与"最近一段"的语义差别
            很大：抽样里两个相邻的观察可能隔了几个月，不能拿它推断"最近怎样"
    """
    if previous_profile_text:
        carry_section = c("""
        **本次给了你上一版描述。** 说明原料比护栏多，你手上的观察只是最近的一段，
        更早的信息只存在于上一版描述里。请把两者**合并并精炼压缩**：上一版里
        **长期仍然成立的核心主线与群文化**保留，已被新观察推翻或过时的按新的改写，
        **一次性闲聊、单次价格/吐槽与琐碎流水果断删减**，绝不逐轮只增不减地堆砌成流水账。

        <previous_profile>
        {previous_profile}
        </previous_profile>
        """).format(previous_profile=previous_profile_text)
    elif sampled:
        carry_section = c("""
        **注意原料是"抽样"，不是"最近一段"，也不是全量。** 这个场地存在很久、观察太多，
        所以我们把**整段历史等距抽样**给你：相邻两条可能相隔几个月。请据此写一份
        **跨时间也成立**的描述（这是什么地方、长期氛围与规矩、反复出现的话题），
        **不要**把某一条观察当成"现状"，也不要写只在某几天成立的东西。
        这是第一版，没有旧版本可参考，请从零写。
        """)
    else:
        carry_section = "这次给你的是**全量**原料，请从零重写整份描述，不要保留任何你记忆里的旧版本。"

    # 必须先 dedent 模板、再插值——否则插进来的多行文本自带 0 缩进，
    # 会把 cleandoc 的最小缩进拉到 0，整段模板的缩进全部残留进提示词。
    template = c("""
    你在为一个"场地"（一个群 / 一个长期会话）写长期描述。下面是从这个 session 的对话里
    抽取出来的观察（explicit observations），按时间从早到晚排列。**今天是 {today}。**
    请把它们压成一份**场地描述**，供助理进入这个场地时反复当作背景使用。

    {carry_section}

    写作要求：

    1. **只写观察支持得住的内容，区分现实事实与玩梗/反话。** 不要推测、不要补全、
       不要写观察里没有的细节；群内明显的戏言、反话或玩梗绝不当真写成现实事实。
       尤其**不要**从"这些人聊游戏"推断"这是个游戏群"——除非对话本身说得出来。
    2. **区分"声明"与"实际"。** 如果观察到有人立过规矩、或者规矩被反复打破，
       写成「据说/规定 ……，但实际 ……」。这种不一致本身是最有价值的信息。
    3. **保住具体性。** 群内特有的说法、梗、称呼、专有名词要原样留住。
    4. **成员构成一节必须逐字引用 <session_stats> 的数字**，不要自己数、不要自己估。
       特别地：**纯潜水的人不会出现在下面的观察里**——如果统计给了潜水人数，
       就照写；如果统计说名册未知，就写"人数不明"，**不要假装群里只有出现过的人**。
       统计里标了「名册同步于 ……」的，按它的新鲜度说话：标了 ⚠️ 过时的，
       要写成"据较早的名册"而不是现状。
    5. 用「今天」判断时效。已经过去的临时事件（某次活动、某场考试）不要写成现状。
    6. **精炼提纯，果断舍弃一次性琐碎内容。** 这是给助理快速进入语境的**紧凑场地简报**，
       不是聊天流水账；只保留跨周反复出现的主线、稳定的群文化、核心常驻成员与真正常用的圈内黑话。
       单次商品价格、单次吃喝/天气/熬夜吐槽、一次性玩梗或只出现一两次的话题**直接删掉**，
       不要为了“面面俱到”把每条观察都塞进来。
    7. **同名不等于同人，改名不等于换人。** 标注「曾用名：X」的人，较早的观察里
       可能就用 X 称呼他，那是同一个人；而统计里若提示"不止一个人用相同的群名片"，
       那几个**是不同的人**，不要合并成一个。
    8. 用**观察本身的语言**输出（观察是中文就写中文）。
    9. 输出就是描述正文本身——不要前言、不要解释、不要元评论、不要复述这些要求。

    固定分节（按此顺序，节标题原样使用）：

    {section_spec}

    {stats_text}

    <observations count="{observation_count}">
    {observations_text}
    </observations>

    硬上限：{max_tokens} token（正文请控制在 1500–2500 字以内）。宁可短而准，绝不要长而散。
    """)

    return template.format(
        today=today,
        carry_section=carry_section,
        section_spec=_format_section_spec(),
        stats_text=stats_text,
        observation_count=observation_count,
        observations_text=observations_text,
        max_tokens=max_tokens,
    )


def _format_observations(observations: list[tuple[str, datetime]]) -> str:
    """``[YYYY-MM-DD] 内容`` 的时间正序列表，日期按 ``REPRESENTATION.TIMEZONE`` 对齐。"""
    lines: list[str] = []
    for content, created_at in observations:
        day = _format_local_date(created_at)
        lines.append(f"[{day}] {content}")
    return "\n".join(lines)


async def _fetch_session_observations(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    limit: int,
    *,
    stratified: bool = False,
) -> tuple[list[tuple[str, datetime]], bool]:
    """取该 session 的 explicit 观察（时间正序）以及是否真实截断。

    刻意**不**按 observer 过滤：同一条消息会被 deriver 写进每个 observer 的 collection
    （§16.4），所以没有任何单一 observer 是"权威"的。改为按内容去重，
    这样无论这个 session 有哪些 collection 都能拿到一份干净的原料。
    同时排除 ``IGNORED_OBSERVED_PREFIXES``（如 ``self_``）开头的 bot 自观测文档。

    ``stratified``（§28.6）：**第一次**压缩时没有上一版可续，如果仍然只取最近一段，
    一个有 4 万条消息的群会得到一份只覆盖最近两天的"场地描述"。所以首次改为
    **按整段历史等距抽样**——均匀覆盖，样本量不变。第二次起回到"最近窗口 + 续压上一版"，
    因为那时近期密度才是更该保住的东西。
    """
    if stratified:
        return await _fetch_stratified(db, workspace_name, session_name, limit)

    stmt = (
        select(models.Document.content, models.Document.created_at)
        .where(
            models.Document.workspace_name == workspace_name,
            models.Document.session_name == session_name,
            models.Document.level == "explicit",
            models.Document.deleted_at.is_(None),
            *_ignored_observed_clauses(),
        )
        .order_by(models.Document.created_at.desc(), models.Document.id.desc())
        .limit((limit + 1) * 2)
    )
    rows = (await db.execute(stmt)).all()

    seen: set[str] = set()
    deduped: list[tuple[str, datetime]] = []
    for content, created_at in rows:
        key = content.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append((content, created_at))
        if len(deduped) > limit:
            break

    truncated = len(deduped) > limit
    if truncated:
        deduped = deduped[:limit]

    deduped.reverse()  # 时间正序送进提示词
    return deduped, truncated


async def _fetch_stratified(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    limit: int,
) -> tuple[list[tuple[str, datetime]], bool]:
    """等距抽样：整段历史里均匀取约 ``limit`` 条，返回 ``(observations, truncated)``。

    用窗口函数在 SQL 里算 ``row_number`` 与总数，只把抽中的行取回来——**不把整个
    历史拉进内存**。抽样按物理行做（含跨 observer 的重复），再把重复留给后面的按内容
    去重，所以 stride 按 ``limit * 2`` 算，与上面的余量一致。

    ``rn = 1``（最早）与 ``rn = total``（最新）都会被选中，所以描述同时有最老的锚点和
    最新的锚点；中间是均匀的。
    """
    want = max(1, (limit + 1) * 2)
    numbered = (
        select(
            models.Document.content.label("content"),
            models.Document.created_at.label("created_at"),
            func.row_number()
            .over(order_by=(models.Document.created_at, models.Document.id))
            .label("rn"),
            func.count().over().label("total"),
        )
        .where(
            models.Document.workspace_name == workspace_name,
            models.Document.session_name == session_name,
            models.Document.level == "explicit",
            models.Document.deleted_at.is_(None),
            *_ignored_observed_clauses(),
        )
        .subquery()
    )
    # `floor` is load-bearing, not decoration: SQLAlchemy renders `/` on an integer
    # expression as `CAST(x AS NUMERIC)` to keep *true* division, so `total / want` is
    # 4.28 rather than 4. A fractional stride makes `% stride == 0` match almost
    # nothing, which silently collapses the sample to just the two pinned endpoints —
    # observed directly, and exactly the kind of bug that looks like "it works".
    stride = func.greatest(1, func.floor(numbered.c.total / want))
    stmt = (
        select(numbered.c.content, numbered.c.created_at)
        .where(
            (numbered.c.total <= want)
            # `rn = total` is pinned so the **newest** explicit observation is always in
            # the sample. A pure stride would drop it whenever `total - 1` is not a
            # multiple of the stride, and with it any anchor for "how things are now".
            | (numbered.c.rn == numbered.c.total)
            | (((numbered.c.rn - 1) % stride) == 0)
        )
        .order_by(numbered.c.created_at, numbered.c.rn)
    )
    rows = (await db.execute(stmt)).all()

    seen: set[str] = set()
    deduped: list[tuple[str, datetime]] = []
    for content, created_at in rows:
        key = content.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append((content, created_at))

    # 去重后多于 limit 才算真实截断——再等距降采样一次，保住"均匀覆盖"，两端显式保留。
    truncated = len(deduped) > limit
    if truncated:
        total = len(deduped)
        if limit == 1:
            deduped = [deduped[total // 2]]
        else:
            deduped = [deduped[(i * (total - 1)) // (limit - 1)] for i in range(limit)]
    return deduped, truncated


async def refresh_session_profile_if_needed(
    workspace_name: str,
    session_name: str,
    message_seq_in_session: int,
    *,
    run_id: str | None = None,
    task_name: str | None = None,
) -> schemas.SessionProfile | None:
    """按条数节流地刷新场地描述。

    触发点与 ``summarizer.summarize_if_needed`` 并列（`deriver/consumer.py::process_summary_task`），
    用的也是同一种节流：``message_seq_in_session % MIN_MESSAGES_BETWEEN == 0``。
    不同的是常数大得多——描述是稳定层，不是流水。

    和 `compress_profile` 一样，这个函数**不抛异常**：它是会话维护的增强步骤，
    失败只该告警，不该影响 summary 或队列推进。

    Args:
        workspace_name: 工作区名
        session_name: 会话名
        message_seq_in_session: 触发消息在该 session 内的序号
        run_id: 上游 run_id，仅用于遥测串联
        task_name: metric task 名；给了就记进度指标

    Returns:
        刷新成功时返回新描述；跳过或失败时返回 None。
    """
    cfg = settings.SESSION_PROFILE
    if not cfg.ENABLED:
        return None

    start = time.perf_counter()
    previous: schemas.SessionProfile | None = None

    # 第一个 DB 窗口：只读。先查 previous 与 stats 判触发条件，满足再拉观察。
    async with tracked_db("session_profile.fetch") as db:
        try:
            previous = await crud.get_session_profile(
                db, workspace_name, session_name=session_name
            )
        except ResourceNotFoundException:
            previous = None

        stats = await crud.get_session_stats(
            db, workspace_name, session_name=session_name
        )
        if stats is None:
            logger.debug(
                "Session %s/%s vanished before profile refresh",
                workspace_name,
                session_name,
            )
            return None

        if previous is None:
            if stats.message_count < SESSION_PROFILE_COLD_START_MIN_MESSAGES:
                return None
        else:
            if (
                stats.message_count - (previous.sample_messages or 0)
                < cfg.MIN_MESSAGES_BETWEEN
            ):
                return None

        observations, truncated = await _fetch_session_observations(
            db,
            workspace_name,
            session_name,
            cfg.MAX_INPUT_OBSERVATIONS,
            stratified=previous is None,
        )

    if not observations:
        logger.debug(
            "No explicit observations for %s/%s; skipping session profile",
            workspace_name,
            session_name,
        )
        return None

    # 首次 + 抽样命中上限 = 原料是**历史等距抽样**，不是"最近一段"。
    # 提示词必须说清是哪一种，否则模型会把抽样样本当成完整历史来下结论。
    sampled = previous is None and truncated

    prompt = session_profile_prompt(
        observations_text=_format_observations(observations),
        observation_count=len(observations),
        stats_text=crud.stats_block(stats),
        max_tokens=cfg.MAX_TOKENS,
        today=_format_local_date(datetime.now(UTC)),
        previous_profile_text=previous.text if previous else None,
        sampled=sampled,
    )

    trace_id = generate_nanoid()
    try:
        response = await honcho_llm_call(
            model_config=cfg.MODEL_CONFIG,
            prompt=prompt,
            max_tokens=cfg.MAX_TOKENS,
            telemetry=LLMTelemetryContext(
                workspace_name=workspace_name,
                call_purpose=CallPurpose.DREAM_SESSION_PROFILE.value,
                parent_category="summary",
                run_id=run_id,
                trace_id=trace_id,
                span_id=trace_id,
                session_id=session_name,
                track_name="Session Profile",
            ),
        )
    except Exception:
        logger.exception(
            "Session profile LLM call failed for %s/%s", workspace_name, session_name
        )
        if task_name:
            accumulate_metric(task_name, "session_profile_error", 1, "count")
        return None

    text = (response.content or "").strip()
    if not text:
        # 空输出**绝不覆盖**已有描述——旧的总比没有好。
        logger.error(
            "Empty session profile output for %s/%s (finish_reasons=%s)",
            workspace_name,
            session_name,
            response.finish_reasons,
        )
        if task_name:
            accumulate_metric(task_name, "session_profile_empty", 1, "count")
        return None

    window_oldest = _format_local_date(observations[0][1])
    window_newest = _format_local_date(observations[-1][1])
    if truncated and previous is not None:
        oldest = previous.oldest or window_oldest
        observation_count = previous.observation_count + len(observations)
    else:
        oldest = window_oldest
        observation_count = len(observations)

    profile = schemas.SessionProfile(
        text=text,
        observation_count=observation_count,
        sample_messages=stats.message_count,
        speaker_count=stats.speaker_count,
        member_count=stats.member_count,
        lurker_count=stats.lurker_count,
        oldest=oldest,
        newest=window_newest,
        compressed_at=utc_now_iso(),
        truncated=truncated,
    )

    # 第二个 DB 窗口：只写。
    async with tracked_db("session_profile.save") as db:
        try:
            await crud.set_session_profile(
                db, workspace_name, profile, session_name=session_name
            )
        except Exception:
            logger.exception(
                "Failed to save session profile for %s/%s",
                workspace_name,
                session_name,
            )
            if task_name:
                accumulate_metric(task_name, "session_profile_save_error", 1, "count")
            return None

    logger.info(
        "Session profile refreshed for %s/%s: seq=%s, %s observations, %s speakers%s",
        workspace_name,
        session_name,
        message_seq_in_session,
        observation_count,
        stats.speaker_count,
        f", {stats.lurker_count} lurkers" if stats.lurker_count is not None else "",
    )
    if task_name:
        accumulate_metric(
            task_name, "session_profile_observations", len(observations), "count"
        )
        accumulate_metric(task_name, "session_profile_chars", len(text), "count")
        accumulate_metric(
            task_name,
            "session_profile_duration",
            (time.perf_counter() - start) * 1000,
            "ms",
        )

    return profile
