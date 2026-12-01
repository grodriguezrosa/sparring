# 0003. Score each answer before the interviewer replies, and let code choose the next move

- Status: Accepted
- Date: 2026-11-25

## Context

The MVP flow says each answer is scored against a rubric derived from the job offer, and that the scores decide whether to follow up or move on. ADR 0001 chose Jev as the judge; the rubric is each plan topic's `good_answer_signals`.

Two questions were open:

1. When to score. The voice agent calls our custom LLM endpoint (ADR 0002) once per turn, and the candidate is waiting for the reply.
2. Who decides the next move. Until now the interviewer LLM decided on its own when to follow up or change topic, guided only by the prompt.

## Options considered

1. **Score in the background, after replying.** No added wait, but the decision arrives one turn late: the interviewer would follow up or move on based on the previous answer, not the one just given.
2. **Score before replying, in the same request.** Adds the judge's latency (~0.2-0.3 s measured) to every turn, but the move always follows from the latest answer.
3. **Let the LLM keep deciding, and only store scores for the report.** Simplest, but the scores would not drive the interview, and the LLM's choices cannot be tested or tuned.

## Decision

Option 2. On each turn the endpoint scores the candidate's latest answer (everything said since the interviewer's last message) against the current topic's signals, then a small policy in code (`app/services/interview_flow.py`) picks the move:

- **rephrase** when the judge says the candidate did not answer (once per question);
- **follow up** when the answer is vague, or the judge is not confident it is covered (at most two per topic);
- **next topic** when the answer scores "solid" (3 of 4) or the judge confidently says move on, when the follow-ups are used up, or when the topic's minutes are over;
- **wrap up** after the last topic or when the interview time is over.

The interviewer LLM receives the move as an instruction ("Your next move: ...") and only phrases it. The instruction refers to topics by number; plan text stays inside the delimited, untrusted plan block.

The extra wait was accepted on purpose: a human interviewer also pauses to think about an answer before asking the next question, and 0.2-0.3 s is well inside that.

## Evidence

- Jev latency with a reused connection: ~0.2-0.3 s (ADR 0001); the first call on a new connection took 0.5-0.9 s.
- The same turn reached the endpoint more than once in earlier experiments (ElevenLabs regenerates a reply when the candidate interrupts). Decisions are therefore stored per candidate turn and reused, so an answer is scored once.
- Live check with the real judge and LLM: a one-line answer ("Uso pytest, sin más.") scored 0.93/4 with 0.93 confidence, the policy chose follow-up, and the interviewer asked a concrete follow-up from the plan.

## Consequences

- Every turn waits for the judge. Its timeout is 3 s; if it fails or times out, the turn has no score and the policy falls back to the limits alone (follow up while allowed, then next topic), so the interview never stops and our topic tracking stays in sync with what the interviewer does.
- The policy's thresholds (`SOLID_DEPTH`, `MIN_CONFIDENCE`, follow-up and rephrase limits) are constants with tests. They are first guesses and must be tuned against real interviews and human judgement before scores are shown to users.
- Scores are kept per answer (topic, question, assessment, move) for the final report; the answer text is not kept. They live in memory with the conversation, so they are lost on restart until persistence lands.
- The interviewer can no longer decide to linger on an interesting topic or skip one; that is now the policy's job.
