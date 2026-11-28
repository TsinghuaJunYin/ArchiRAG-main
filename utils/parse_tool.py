import json
import re


def _first_json_value(text):
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    for start, opener in enumerate(stripped):
        if opener not in "{[":
            continue
        closers = []
        in_string = False
        escaped = False
        for end in range(start, len(stripped)):
            char = stripped[end]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                closers.append("}")
            elif char == "[":
                closers.append("]")
            elif char in "}]":
                if not closers or char != closers[-1]:
                    break
                closers.pop()
                if not closers:
                    candidate = stripped[start:end + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    raise json.JSONDecodeError("No valid JSON value found", stripped, 0)


def final_answer_text(response):
    if not isinstance(response, str):
        raise ValueError("The model response must be text")
    text = response.strip()
    while re.match(r"<think>", text, flags=re.IGNORECASE):
        match = re.match(r"<think>.*?</think>\s*", text, flags=re.DOTALL | re.IGNORECASE)
        if match is None:
            raise ValueError("The response contains an unfinished thinking block")
        text = text[match.end():]
    if not text:
        raise ValueError("The model response contains no final answer")
    return text


def extract_json(response, *, strict=False):
    text = final_answer_text(response)
    if strict:
        fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, flags=re.DOTALL | re.IGNORECASE)
        return json.loads(fenced.group(1) if fenced else text)
    return _first_json_value(text)


def insufficient_evidence_answer(question):
    if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", question):
        return "现有证据不足。"
    return "The available evidence is insufficient."


def is_explicit_abstention(answer):
    value = str(answer or "").casefold().strip()
    value = re.sub(r"\s+", " ", value)
    value = value.strip(" \t\r\n.,!?;:，。！？；：\"'“”‘’()（）[]【】")
    if not value or re.search(r"\b(?:but|however|although|instead|therefore)\b|但是|然而|不过|但", value):
        return False
    english_patterns = (
        r"(?:the )?(?:(?:available|provided|retrieved|current|given) ){0,2}(?:evidence|documents|sources|pages|information|materials) (?:does not|do not|did not|cannot|can't|is insufficient to|are insufficient to) (?:provide|contain|support|establish|determine|answer|show|identify|state)? ?(?:(?:enough|sufficient) )?(?:evidence|information)? ?(?:to answer(?: this question)?)?",
        r"i (?:cannot|can't|could not|don't have enough) (?:reliably )?(?:answer|determine|confirm|identify|establish|enough evidence|enough information)(?: this question)?(?: from (?:the )?(?:available|provided|retrieved|current) (?:evidence|documents|sources|pages|information))?",
        r"(?:there is|there are) not enough (?:evidence|information|supporting evidence)(?: to (?:answer|determine|confirm|identify)(?: this question)?)?",
        r"(?:(?:the )?(?:(?:available|provided|retrieved|current|given) ){0,2}(?:evidence|documents|sources|pages|information|materials) (?:is|are) insufficient|insufficient (?:evidence|information))",
        r"i (?:do not|don't) have enough (?:evidence|information)(?: to (?:answer|determine|confirm|identify)(?: this question)?)?",
    )
    chinese_patterns = (
        r"(?:无法|不能)(?:从|根据)?(?:现有|提供的|检索到的|当前)?(?:证据|资料|文档|页面|信息)?(?:回答|确定|判断|确认|识别|证明)(?:这个问题|该问题)?",
        r"(?:现有|提供的|检索到的|当前)?(?:证据|资料|文档|页面|信息)(?:不足|不充分|未提供|无法支持|不能支持)(?:以|来)?(?:回答|确定|判断|确认|识别|证明)?(?:这个问题|该问题)?",
        r"(?:现有)?(?:证据|资料|信息)(?:不足|不充分)(?:无法|不能)(?:根据|从)?(?:现有)?(?:证据|资料|信息)?(?:回答|确定|判断|确认)(?:这个问题|该问题)?",
        r"(?:没有|缺少|未找到)(?:足够的)?(?:证据|资料|文档|页面|信息)(?:来|以)?(?:回答|确定|判断|确认|识别|证明)(?:这个问题|该问题)?",
    )
    compact = re.sub(r"[\s\u3000,，。！？；：.!?;:]+", "", value)
    return any(re.fullmatch(pattern, value) for pattern in english_patterns) or any(
        re.fullmatch(pattern, compact) for pattern in chinese_patterns
    )
