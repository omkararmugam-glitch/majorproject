"""Select concise evidence and repair unsupported local-model explanations."""
import re

from gridmind_rag import deterministic, prompts
from gridmind_rag.text_utils import content_tokens, sentences, citations_in
from gridmind_rag.verify import verify_answer, supported_answer


def evidence_chunks(question, chunks, limit=3):
    query = set(content_tokens(question)) - {"published", "research", "say", "reports", "explain", "according"}
    if "soiling" in query:
        query |= {"dust", "dirt", "contamination", "loss", "losses", "energy"}
    candidates = []
    for chunk in chunks:
        body = chunk["text"].split("\n", 1)[-1]
        ranked = []
        for sentence in sentences(body):
            words = sentence.split()
            if len(words) < 7 or len(words) > 85 or deterministic._bibliographic(sentence):
                continue
            quantitative = bool(re.search(r"\d|how much|how many|how long|percentage|quantif|threshold|critical|coefficient|duration", question, re.I))
            if not quantitative and re.search(r"\d", sentence):
                continue
            if re.search(r"(?:\b(?:as|where|following|shown|below|above)|[:=])\s*$", sentence, re.I):
                continue
            if re.search(r"\b(?:table|figure|section)\s+\d", sentence, re.I) or "=" in sentence:
                continue
            tokens = set(content_tokens(sentence))
            shared = len(query & tokens)
            if shared < min(2, len(query)):
                continue
            relation = bool(re.search(r"\b(increas\w*|decreas\w*|reduc\w*|loss\w*|affect\w*|caus\w*|depend\w*)\b", sentence, re.I))
            score = shared / max(len(query), 1) + .5 * relation
            ranked.append((score, sentence))
        if ranked:
            ranked.sort(key=lambda item: -item[0])
            selected = [sentence for _, sentence in ranked[:2]]
            candidates.append((ranked[0][0], dict(chunk, text=chunk["text"].split("\n")[0] + "\n" + " ".join(selected))))
    candidates.sort(key=lambda item: -item[0])
    return [chunk for _, chunk in candidates[:limit]] or chunks[:limit]


def atomic_citations(text):
    from gridmind_rag.text_utils import strip_citations
    output = []
    for sentence in sentences(text):
        ids = citations_in(sentence)
        clauses = re.split(r";\s*|,\s+and\s+(?=(?:the|a|an|it|they|this|these|module|power|solar)\b)",
                           sentence, flags=re.I)
        if len(clauses) == 1:
            output.append(sentence)
            continue
        for clause in clauses:
            own = citations_in(clause) or ids
            claim = strip_citations(clause).strip().rstrip(".")
            if claim:
                claim = claim[0].upper() + claim[1:]
                output.append(claim + " " + " ".join("[" + cid + "]" for cid in own) + ".")
    return " ".join(output)


def causal_pair(text):
    # Return cause and effect token sets for explicit causal wording.
    backward = re.search(r"\bbecause(?: of)?\b|\bcaused by\b", text, re.I)
    if backward:
        return set(content_tokens(text[backward.end():])), set(content_tokens(text[:backward.start()]))
    forward = re.search(r"\b(?:leading to|leads? to|results? in|resulting in|causes?)\b", text, re.I)
    if forward:
        return set(content_tokens(text[:forward.start()])), set(content_tokens(text[forward.end():]))
    return None


def check_causal_direction(report, provided):
    for claim in report["claims"]:
        generated = causal_pair(claim["claim"])
        if not generated:
            continue
        for cid in claim["valid_citations"]:
            for sentence in sentences(provided[cid]["text"].split("\n", 1)[-1]):
                source = causal_pair(sentence)
                if not source:
                    continue
                reverse_cause = len(generated[0] & source[1])
                reverse_effect = len(generated[1] & source[0])
                direct = len(generated[0] & source[0]) + len(generated[1] & source[1])
                if reverse_cause and reverse_effect and reverse_cause + reverse_effect >= direct + 2:
                    claim["supported"] = False
                    claim["status"] = "causal_direction_reversed"
    report["n_supported"] = sum(claim["supported"] for claim in report["claims"])
    report["support_rate"] = report["n_supported"] / report["n_claims"] if report["n_claims"] else 0
    return report


def synthesize(run, question, chunks, purpose, site_data=False):
    """Verify every generated claim, retry once with feedback, then retain supported evidence."""
    selected = chunks[:4] if site_data else evidence_chunks(question, chunks)
    provided = {chunk["chunk_id"]: chunk for chunk in chunks}
    aliases = {f"S{i}": chunk["chunk_id"] for i, chunk in enumerate(selected, 1)}
    prompt_chunks = [dict(chunk, chunk_id=f"S{i}") for i, chunk in enumerate(selected, 1)]
    system = prompts.SYSTEM + (
        "\nAnswer every part of the research question directly in two or three concise, complete sentences. "
        "Each sentence must contain ONE claim from ONE supplied excerpt. "
        "Every sentence MUST end with a citation such as [S1], using the short source IDs supplied below. "
        "Use simple language and preserve the scope of any study or installation. "
        "Preserve the direction of cause and effect. Conditions causing a loss are not consequences of that loss. "
        "Do not generalize a particular installation's numerical coefficient to all solar panels. "
        "Do not add site metrics, bibliographic descriptions, or combine unrelated facts. "
        "Return plain text, not JSON.")
    if site_data:
        system = system.replace("research question", "dataset question")
        system = system.replace("Do not add site metrics, bibliographic descriptions, or combine unrelated facts.",
                                "Copy site values exactly from the supplied evidence. Do not infer causes, invent"
                                " accuracy claims, or combine unrelated facts. Explain the meaning and limitations.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": question + "\n" + prompts.wrap_documents(prompt_chunks)}]
    reports = []
    best = None
    best_text = ""
    for attempt in range(2):
        response = run.budget.call(run.client, messages,
                                  purpose=purpose if attempt == 0 else purpose + "_repair",
                                  max_tokens=360, model=run.settings.synthesis_model or run.settings.model)
        if response is None or not response.ok or not response.text.strip():
            break
        text = response.text.strip()
        text = re.sub(r"\[(S\d+)\]", lambda match: "[" + aliases.get(match[1], match[1]) + "]", text)
        text = atomic_citations(text)
        report = check_causal_direction(verify_answer(text, provided, run.settings), provided)
        reports.append(report)
        text = supported_answer(report)
        if best is None or report["n_supported"] > best["n_supported"]:
            best, best_text = report, text
        if report["n_supported"] and report["n_supported"] == report["n_claims"]:
            best, best_text = report, text
            break
        bad = [claim["claim"] + " (verification: " + claim["status"] + ")"
               for claim in report["claims"] if not claim["supported"]]
        messages = messages + [{"role": "assistant", "content": response.text},
            {"role": "user", "content": "The following claims were not supported by their cited excerpts: "
             + " | ".join(bad[:3]) + ". Correct the answer using only a single clear statement from each excerpt. "
             "End EVERY sentence with its short source citation, such as [S1]. "
             "Omit details that the excerpt does not establish."}]
    if not best_text.strip():
        fallback = deterministic.generate(question, selected)["answer"]
        best = verify_answer(fallback, provided, run.settings)
        best_text = supported_answer(best)
        best["fallback"] = "Verified source statements used after local generation could not be supported."
    best = dict(best or verify_answer("", provided, run.settings))
    best["generation_attempts"] = len(reports)
    best["model_draft_checks"] = reports
    return best_text, best

