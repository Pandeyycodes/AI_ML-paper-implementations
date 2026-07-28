# What it takes to catch accounting fraud with a model

Accounting fraud is rare. In the standard research dataset — 146,045
company-years of US public firms from 1990 to 2014 — only 964 are confirmed
frauds. That is 0.66%, about one in every 151. This rarity is the whole problem,
and it is where most attempts quietly go wrong.

I built LedgerGuard to replicate a 2020 *Journal of Accounting Research* paper by
Bao and coauthors, and then push a few steps past it. Here is what I learned.

## Accuracy is a trap

If you build a fraud model and report 99% accuracy, you have built nothing. A
model that labels every single firm "not fraud" is 99.34% accurate on this data,
and it catches zero frauds. Accuracy rewards silence.

So LedgerGuard never reports accuracy. It reports how well the model *ranks*
firms. The real-world question is not "is this firm fraudulent, yes or no" — it
is "I can afford to audit the 50 riskiest firms this quarter, how many of my 50
are real." That is what AUC and NDCG@k measure, and those are the only numbers I
tracked.

## You cannot just split by date

The obvious way to test a model over time is to train on old years and test on
new ones. For fraud, that quietly cheats. Fraud takes about two years to surface
— the average gap between when a firm cooks its books and when the SEC catches
it is roughly 24 months. So a company-year from last year that looks clean in
your data may simply be a fraud nobody has discovered yet, mislabeled as honest.

Train on that, and you are teaching the model that real frauds are normal. To
avoid it, LedgerGuard leaves a two-year gap: to score year T, it only trains on
data through year T-2 and throws year T-1 away entirely. It costs data. It is
also the difference between an honest test and a fooled one.

## Raw numbers beat clever ratios

The paper's headline claim is counterintuitive: 28 raw accounting line items —
receivables, inventory, cash, and so on — outperform the 14 carefully designed
financial ratios that earlier fraud research relied on. I reproduced this. The
raw variables scored 0.72 AUC against 0.60 for the ratios. Modern tree models
find the useful combinations of raw inputs on their own, and hand-built ratios
mostly throw information away before the model ever sees it.

## Adding fraud theory helps — but be honest about how much

I added features grounded in actual forensic accounting: the Beneish M-Score
(which flags earnings manipulation), the Altman Z-Score (financial distress,
which gives managers a motive), year-over-year jumps, and every dollar figure
rescaled by company size so a $10B firm and a $100M firm are comparable.

On the paper's model these lifted AUC from 0.72 to 0.75 and roughly doubled the
top-of-list precision. On a stronger gradient-boosting model, though, they
barely moved AUC — the model already extracted those patterns from the raw
numbers. They still earned their place for two reasons: they sharpened accuracy
at the very top of the ranking, where an auditor's budget actually is, and they
make the model explainable. When it flags a firm, I can point to a Beneish
component or a distress score, not a black box.

## Does the language in the filings help?

Frauds have to write their annual reports too, and there is a long-standing idea
that deceptive writing reads differently — vaguer, more hedged, harder to parse.
So I pulled real 10-K filings from the SEC's EDGAR system for 79 firms, extracted
the management discussion section, and measured its language.

The signal is real but modest. Fraudulent filings were measurably harder to read,
used more hedging words ("may," "approximately," "generally"), leaned more on
uncertainty, and ran longer. Adding these text features nudged AUC from 0.748 to
0.765 — a real improvement, but small enough to sit inside the statistical noise.
I report it as directional, not decisive. Overselling a 0.017 bump would be the
same dishonesty as reporting accuracy.

## What the model actually looks at

The most important signals turned out to be asset composition (how much of the
balance sheet is fixed assets versus cash), stock issuance, and distress. That
last one matters: firms raising money and under financial pressure are exactly
the ones with motive. In one case the model ranked a confirmed fraud — the
UnitedHealth stock-options matter — in the top 0.1% of 35,000 firms, without ever
being told it was fraud.

## The honest ceiling

LedgerGuard lands around 0.78 AUC out of sample. That is not 0.99, and it should
not be. Catching fraud two years before it is public, with a strict gap and no
peeking, is genuinely hard, and results in the high-0.70s are where the serious
literature sits. Any fraud model claiming near-perfect scores is almost certainly
leaking future information.

A model like this does not replace an auditor. It hands them a ranked list worth
starting from — and it is honest about how good that list is.
