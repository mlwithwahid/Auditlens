## 18-12-2026 - Benchmark summary
- Model: gemini-3.5-flash-lite; label: baseline-flash-lite-provisional
- Accuracy: 100.00% (20/20); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Wrongly refused: 0.00%; invalid output: 0.00%; sandbox error: 0.00%; provider error: 0.00%
- Total cost: $0.02706870; average latency: 7.601s; failed ids: none

## 19-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: messy-flash-lite
- Accuracy: 33.33% (3/9); by category: aggregate 0.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; group_by 0.00%; ratio 0.00%; time_trend 0.00%; top_k 100.00%; unanswerable 100.00%
- Wrongly refused: 0.00%; invalid output: 22.22%; sandbox error: 22.22%; provider error: 10.00%
- Total cost: $0.02504920; average latency: 8333.053s; failed ids: q001, q002, q003, q004, q006, q007, q009
- Attempts > 1: 5/10 (50.00%)

