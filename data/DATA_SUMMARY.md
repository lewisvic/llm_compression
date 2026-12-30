# Dataset Summary

Generated: 2026-12-30T16:25:34.524427+00:00
Seed: 42

## MMLU-Pro
- Full test split: **12032** examples (`data/mmlu_pro_test.jsonl`)
- Quick split: **100** examples (`data/mmlu_pro_100.jsonl`)
- Categories represented in quick split: 14/14

| Category | Full | Quick |
|---|---:|---:|
| biology | 717 | 8 |
| business | 789 | 7 |
| chemistry | 1132 | 7 |
| computer science | 410 | 7 |
| economics | 844 | 7 |
| engineering | 969 | 7 |
| health | 818 | 8 |
| history | 381 | 7 |
| law | 1101 | 7 |
| math | 1351 | 7 |
| other | 924 | 7 |
| philosophy | 499 | 7 |
| physics | 1299 | 7 |
| psychology | 798 | 7 |

## LiveBench
- Full test split: **1436** examples (`data/livebench_test_all.jsonl` + per-category files)
- Quick split: **100** examples (`data/livebench_100.jsonl`)
- Categories represented in quick split: 6/6

| Category | Full | Quick | Tasks (Full) | Tasks (Quick) |
|---|---:|---:|---|---|
| language | 190 | 15 | connections:100, plot_unscrambling:40, typos:50 | connections:5, plot_unscrambling:5, typos:5 |
| reasoning | 200 | 20 | spatial:50, web_of_lies_v2:50, zebra_puzzle:100 | spatial:7, web_of_lies_v2:6, zebra_puzzle:7 |
| math | 368 | 20 | AMPS_Hard:150, math_comp:146, olympiad:72 | AMPS_Hard:7, math_comp:7, olympiad:6 |
| data_analysis | 150 | 15 | cta:50, tablejoin:50, tablereformat:50 | cta:5, tablejoin:5, tablereformat:5 |
| instruction_following | 400 | 20 | paraphrase:100, simplify:100, story_generation:100, summarize:100 | paraphrase:5, simplify:5, story_generation:5, summarize:5 |
| coding | 128 | 10 | LCB_generation:78, coding_completion:50 | LCB_generation:5, coding_completion:5 |

