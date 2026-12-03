# Speaker report

Deck: `paper/beamer/main.tex`  
Twelve slides. About ten minutes. Recompile on Overleaf with pdfLaTeX after uploading `main.tex` and `figures/`.

Decision is terracotta. Latent is teal. That coloring is the same on the cards and on the charts.

The three models that wrote the lists are not named in the paper. Do not say Gemini, GPT, or Llama unless you know which batch used which product. Say what slide 4 says.

## Slide 1 — Title

**Say.** “We ask only when the answer on this turn would change. Decision is the terracotta case. Latent is the teal case.”

## Slide 2 — One test

**On the slide.** Three boxes, not a sentence with the action shoved to the right.

**Say.** “If the immediate answers differ, ask. If they match and a follow-up does not, answer and store the reading. If neither list changes, just answer.”

## Slide 3 — Two cases

**Say the terracotta card, then the teal card.** Bank: the path and the lobby differ, so we ask. Census: both readings say every 10 years, and the year is 2021 or 2022. Then read the line under the cards, including both quotation marks: asking which census was meant does not change “every 10 years.”

## Slide 4 — What is proposed, and what is decided

**Say.** “Three hosted models are rotated across 51 batches. One batch is a block of questions given to one model. One question moves left to right: the question, then k readings with the immediate answers and the follow-up answers, then the string rule. The rule is deterministic. The paper does not name the three products, so do not say Gemini, GPT, or Llama.”

## Slide 5 — Same string

**Say.** “Nu lowercases, rewrites a percent sign as the word percent, and turns other punctuation into spaces. Two strings match only if that result is identical. Fifteen percent with a sign matches fifteen percent in words. A paraphrase does not. Cosine at 0.72 scores F1 0.848 here, so it is not the rule.”

The parentheses on this slide are closed. If a compile ever clips them, the equation was too wide again.

## Slide 6 — Label and action

**Say, left table then right table.** “None if there is one reading, or both lists match. Decision if there are two readings and the immediate answers differ. Latent if the immediate answers match and the follow-ups do not. The action is ask, answer and record, or answer. F1 at the bottom is the ask-or-answer score. A latent item counts as not asking, so this gold does not reward the stored reading.”

## Slide 7 — Policies, chart and numbers together

The chart stays on screen while you say the bullets.

**Say.** “Teal is accuracy. Terracotta is F1. Ask if the answers differ: precision 0.931, F1 0.911. Always asking is 0.697. Asking whenever there are two readings is higher by 0.007 and has precision 0.928. We keep the lower F1 because the question names both answers on all 1,026 decision items. A question that only lists the readings does that 4 times. The 1,026 is true because the question is that list. Say so if someone pushes.”

## Slide 8 — Where the questions land

**Say.** “1,026 decision, 955 none, 21 latent. Latent is 1 percent of this factoid set. The short bar is the rate, not a failed label. Among multiple-answer questions, 89.3 percent are decision and 1.5 percent are latent.”

## Slide 9 — The matrix, still on screen

**Say.** “Rows are AmbigQA. Columns are our label. 955 of the multiple-answer questions are decision. 16 are latent. 856 single-answer questions are none. A second pass recovered a real second answer on 18 of 116 misses, and F1 moved from 0.902 to 0.911. Ninety-eight multiple-answer questions still labeled none never got a second reading.”

## Slide 10 — Second turn, chart and reading together

**Say.** “Left plot is turn-2 match. Right plot is clarification turns. Teal is the 21 AmbigQA questions. Terracotta is the 128 authored items. Ask if k is at least 2 matches and spends one turn. This rule and store match and spend zero turns. Forget is one half. On the teal bars that half is measured. On the terracotta bars the items were written so the follow-ups differ.”

## Slide 11 — Not claimed

Read the authored-set line and the line that no model reply was collected. Leave the rest for questions.

## Slide 12 — Close

**Say, then stop.** “Ask only when the immediate answer would change. Precision 0.931, F1 0.911, against 0.697 for always asking. On all 21 latent questions, storing the reading matches the follow-up and spends no turn.”

## If they ask

| Question | Answer |
|---|---|
| Which model wrote the readings? | Three hosted models, one per batch. The paper does not name them. Each question got one proposal. |
| Why is F1 not the highest? | Ask-if-k-at-least-2 is higher by 0.007. Its precision is lower, and it does not keep the two answers. |
| Is latent common? | 21 of 2,002. 1.5 percent of the multiple-answer questions. |
| Did you run IntentSim? | No. Nor the Rao and Daumé ranker, nor SpanSeqGen. |
| Are the terracotta bars natural data? | No. Those 128 authored items were written. The teal bars are the 21 AmbigQA questions. |
