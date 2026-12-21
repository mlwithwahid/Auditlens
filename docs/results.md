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

## 19-12-2026 - Benchmark summary (variant: superstore_with_missing)
- Model: gemini-3.5-flash-lite; variant: superstore_with_missing; label: messy-flash-lite
- Accuracy: 50.00% (1/2); by category: aggregate 0.00%; group_by 100.00%
- Wrongly refused: 0.00%; invalid output: 0.00%; sandbox error: 50.00%; provider error: 80.00%
- Total cost: $0.00822870; average latency: 14.432s; failed ids: q001, q003, q004, q005, q006, q007, q008, q009, q010
- Attempts > 1: 2/10 (20.00%)

## 19-12-2026 - Benchmark summary (variant: superstore_with_missing)
- Model: gemini-3.5-flash-lite; variant: superstore_with_missing; label: messy-flash-lite
- Accuracy: 50.00% (5/10); by category: aggregate 0.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; group_by 100.00%; ratio 100.00%; time_trend 0.00%; top_k 100.00%; unanswerable 100.00%
- Wrongly refused: 0.00%; invalid output: 10.00%; sandbox error: 30.00%; provider error: 0.00%
- Total cost: $0.02594640; average latency: 15.439s; failed ids: q001, q004, q006, q007, q009
- Attempts > 1: 5/10 (50.00%)

## 19-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: messy-flash-lite
- Accuracy: 90.00% (9/10); by category: aggregate 100.00%; ambiguous 100.00%; comparison 0.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 9/10 (90.0%); ids: h001, h002, h003, h004, h005, h006, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 1/10 (10.0%); ids: h007; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01382330; average latency: 6.8s; failed ids: h007
- Attempts > 1: 0/10 (0.00%)

## 19-12-2026 - Benchmark summary (variant: hr_with_missing)
- Model: gemini-3.5-flash-lite; variant: hr_with_missing; label: messy-flash-lite
- Accuracy: 90.00% (9/10); by category: aggregate 100.00%; ambiguous 100.00%; comparison 0.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 9/10 (90.0%); ids: h001, h002, h003, h004, h005, h006, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 1/10 (10.0%); ids: h007; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01606280; average latency: 6.8s; failed ids: h007
- Attempts > 1: 0/10 (0.00%)

## 19-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: ablation-noclean
- Accuracy (all questions): 40.00%; excluding provider_error: 40.00% (provider_error count: 0); (4/10 questions); by category: aggregate 0.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; group_by 100.00%; ratio 0.00%; time_trend 0.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 4/10 (40.0%); ids: q002, q005, q008, q010; Wrong-number 3/10 (30.0%); ids: q003, q004, q007; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 3/10 (30.0%); ids: q001, q006, q009; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.03109840; average latency: 17.0s; failed ids: q001, q003, q004, q006, q007, q009
- Attempts > 1: 7/10 (70.00%)

## 19-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: ablation-clean
- Accuracy (all questions): 80.00%; excluding provider_error: 80.00% (provider_error count: 0); (8/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 50.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 8/10 (80.0%); ids: q001, q002, q003, q005, q006, q008, q009, q010; Wrong-number 2/10 (20.0%); ids: q004, q007; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01276010; average latency: 9.0s; failed ids: q004, q007
- Attempts > 1: 0/10 (0.00%)

## 19-12-2026 - Benchmark summary (variant: superstore_with_missing)
- Model: gemini-3.5-flash-lite; variant: superstore_with_missing; label: ablation-clean
- Accuracy (all questions): 80.00%; excluding provider_error: 80.00% (provider_error count: 0); (8/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 50.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 8/10 (80.0%); ids: q001, q002, q003, q005, q006, q008, q009, q010; Wrong-number 2/10 (20.0%); ids: q004, q007; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01397480; average latency: 10.2s; failed ids: q004, q007
- Attempts > 1: 1/10 (10.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: cleaning-v2
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: q001, q002, q003, q004, q005, q006, q007, q008, q009, q010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01318160; average latency: 10.3s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: cleaning-v2
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: q001, q002, q003, q004, q005, q006, q007, q008, q009, q010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01302410; average latency: 10.2s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: cleaning-v2
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: q001, q002, q003, q004, q005, q006, q007, q008, q009, q010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01463340; average latency: 10.7s; failed ids: none
- Attempts > 1: 1/10 (10.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_with_missing)
- Model: gemini-3.5-flash-lite; variant: superstore_with_missing; label: cleaning-v2
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: q001, q002, q003, q004, q005, q006, q007, q008, q009, q010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01303760; average latency: 10.0s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_with_missing)
- Model: gemini-3.5-flash-lite; variant: superstore_with_missing; label: cleaning-v2
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: q001, q002, q003, q004, q005, q006, q007, q008, q009, q010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01428930; average latency: 13.1s; failed ids: none
- Attempts > 1: 1/10 (10.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_with_missing)
- Model: gemini-3.5-flash-lite; variant: superstore_with_missing; label: cleaning-v2
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: q001, q002, q003, q004, q005, q006, q007, q008, q009, q010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01313260; average latency: 16.3s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: h007-check
- Accuracy (all questions): 90.00%; excluding provider_error: 90.00% (provider_error count: 0); (9/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 9/10 (90.0%); ids: h001, h002, h003, h004, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 1/10 (10.0%); ids: h005; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01634680; average latency: 8.1s; failed ids: h005
- Attempts > 1: 1/10 (10.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: hr-repeat
- Accuracy (all questions): 90.00%; excluding provider_error: 90.00% (provider_error count: 0); (9/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 9/10 (90.0%); ids: h001, h002, h003, h004, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 1/10 (10.0%); ids: h005; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01445030; average latency: 8.6s; failed ids: h005
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: hr-repeat
- Accuracy (all questions): 90.00%; excluding provider_error: 90.00% (provider_error count: 0); (9/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 9/10 (90.0%); ids: h001, h002, h003, h004, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 1/10 (10.0%); ids: h005; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01446780; average latency: 7.4s; failed ids: h005
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: hr-repeat
- Accuracy (all questions): 90.00%; excluding provider_error: 90.00% (provider_error count: 0); (9/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 9/10 (90.0%); ids: h001, h002, h003, h004, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 1/10 (10.0%); ids: h005; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01459780; average latency: 7.0s; failed ids: h005
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_with_missing)
- Model: gemini-3.5-flash-lite; variant: hr_with_missing; label: hr-repeat
- Accuracy (all questions): 90.00%; excluding provider_error: 90.00% (provider_error count: 0); (9/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 9/10 (90.0%); ids: h001, h002, h003, h004, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 1/10 (10.0%); ids: h005; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01628730; average latency: 7.4s; failed ids: h005
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_with_missing)
- Model: gemini-3.5-flash-lite; variant: hr_with_missing; label: hr-repeat
- Accuracy (all questions): 90.00%; excluding provider_error: 90.00% (provider_error count: 0); (9/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 9/10 (90.0%); ids: h001, h002, h003, h004, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 1/10 (10.0%); ids: h005; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01660480; average latency: 8.0s; failed ids: h005
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_with_missing)
- Model: gemini-3.5-flash-lite; variant: hr_with_missing; label: hr-repeat
- Accuracy (all questions): 90.00%; excluding provider_error: 90.00% (provider_error count: 0); (9/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 9/10 (90.0%); ids: h001, h002, h003, h004, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 1/10 (10.0%); ids: h005; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01627230; average latency: 7.8s; failed ids: h005
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: cleaning-v3
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: h001, h002, h003, h004, h005, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01381980; average latency: 7.4s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: cleaning-v3
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: h001, h002, h003, h004, h005, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01382230; average latency: 7.2s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: cleaning-v3
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: h001, h002, h003, h004, h005, h006, h007, h008, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01407230; average latency: 6.9s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: cleaning-v3
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: q001, q002, q003, q004, q005, q006, q007, q008, q009, q010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01281810; average latency: 8.9s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: cleaning-v3
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: q001, q002, q003, q004, q005, q006, q007, q008, q009, q010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01276810; average latency: 8.3s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: cleaning-v3
- Accuracy (all questions): 100.00%; excluding provider_error: 100.00% (provider_error count: 0); (10/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 10/10 (100.0%); ids: q001, q002, q003, q004, q005, q006, q007, q008, q009, q010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01274810; average latency: 10.2s; failed ids: none
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: verifier-testset-noclean
- Accuracy (all questions): 40.00%; excluding provider_error: 44.44% (provider_error count: 1); (4/10 questions); by category: aggregate 0.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; ratio 0.00%; time_trend 50.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 4/10 (40.0%); ids: q005, q007, q008, q010; Wrong-number 3/10 (30.0%); ids: q003, q004, q009; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 2/10 (20.0%); ids: q001, q006; Provider-error 1/10 (10.0%); ids: q002; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.02217580; average latency: 12.1s; failed ids: q001, q002, q003, q004, q006, q009
- Attempts > 1: 6/10 (60.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: verifier-testset-noclean
- Accuracy (all questions): 40.00%; excluding provider_error: 50.00% (provider_error count: 2); (4/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_count 0.00%; group_by 0.00%; ratio 0.00%; time_trend 0.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 4/10 (40.0%); ids: q001, q005, q008, q010; Wrong-number 2/10 (20.0%); ids: q003, q009; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 2/10 (20.0%); ids: q002, q006; Provider-error 2/10 (20.0%); ids: q004, q007; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.02222120; average latency: 12.9s; failed ids: q002, q003, q004, q006, q007, q009
- Attempts > 1: 6/10 (60.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: verifier-testset-noclean
- Accuracy (all questions): 20.00%; excluding provider_error: 40.00% (provider_error count: 5); (2/10 questions); by category: aggregate 0.00%; distinct_count 100.00%; filtered_aggregate 0.00%; ratio 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 2/10 (20.0%); ids: q005, q010; Wrong-number 2/10 (20.0%); ids: q003, q004; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 1/10 (10.0%); ids: q001; Provider-error 5/10 (50.0%); ids: q002, q006, q007, q008, q009; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01601180; average latency: 12.2s; failed ids: q001, q002, q003, q004, q006, q007, q008, q009
- Attempts > 1: 5/10 (50.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_with_missing)
- Model: gemini-3.5-flash-lite; variant: superstore_with_missing; label: verifier-testset-noclean
- Accuracy (all questions): 30.00%; excluding provider_error: 37.50% (provider_error count: 2); (3/10 questions); by category: distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; group_by 0.00%; ratio 0.00%; time_trend 50.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 3/10 (30.0%); ids: q005, q006, q010; Wrong-number 2/10 (20.0%); ids: q004, q009; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 3/10 (30.0%); ids: q002, q003, q007; Provider-error 2/10 (20.0%); ids: q001, q008; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.02536490; average latency: 14.5s; failed ids: q001, q002, q003, q004, q007, q008, q009
- Attempts > 1: 7/10 (70.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_with_missing)
- Model: gemini-3.5-flash-lite; variant: superstore_with_missing; label: verifier-testset-noclean
- Accuracy (all questions): 30.00%; excluding provider_error: 33.33% (provider_error count: 1); (3/10 questions); by category: distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; group_by 0.00%; ratio 0.00%; time_trend 0.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 3/10 (30.0%); ids: q005, q008, q010; Wrong-number 2/10 (20.0%); ids: q004, q009; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 2/10 (20.0%); ids: q006, q007; Sandbox-error 2/10 (20.0%); ids: q002, q003; Provider-error 1/10 (10.0%); ids: q001; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.02750380; average latency: 14.0s; failed ids: q001, q002, q003, q004, q006, q007, q009
- Attempts > 1: 7/10 (70.00%)

## 20-12-2026 - Benchmark summary (variant: superstore_with_missing)
- Model: gemini-3.5-flash-lite; variant: superstore_with_missing; label: verifier-testset-noclean
- Accuracy (all questions): 40.00%; excluding provider_error: 57.14% (provider_error count: 3); (4/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 0.00%; ratio 0.00%; time_trend 100.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 4/10 (40.0%); ids: q001, q005, q006, q010; Wrong-number 1/10 (10.0%); ids: q004; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 2/10 (20.0%); ids: q003, q008; Provider-error 3/10 (30.0%); ids: q002, q007, q009; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.02328970; average latency: 13.8s; failed ids: q002, q003, q004, q007, q008, q009
- Attempts > 1: 6/10 (60.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: verifier-testset-noclean
- Accuracy (all questions): 70.00%; excluding provider_error: 87.50% (provider_error count: 2); (7/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 0.00%; filtered_aggregate 100.00%; filtered_count 100.00%; ratio 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 7/10 (70.0%); ids: h002, h003, h004, h005, h006, h009, h010; Wrong-number 0/10 (0.0%); ids: none; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 1/10 (10.0%); ids: h007; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 2/10 (20.0%); ids: h001, h008; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01087540; average latency: 5.9s; failed ids: h001, h007, h008
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: verifier-testset-noclean
- Accuracy (all questions): 80.00%; excluding provider_error: 80.00% (provider_error count: 0); (8/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 0.00%; filtered_aggregate 100.00%; filtered_count 0.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 8/10 (80.0%); ids: h001, h002, h003, h004, h005, h008, h009, h010; Wrong-number 1/10 (10.0%); ids: h006; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 1/10 (10.0%); ids: h007; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01411230; average latency: 6.2s; failed ids: h006, h007
- Attempts > 1: 0/10 (0.00%)

## 20-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: verifier-testset-noclean
- Accuracy (all questions): 70.00%; excluding provider_error: 70.00% (provider_error count: 0); (7/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 0.00%; filtered_aggregate 100.00%; filtered_count 0.00%; group_ratio 100.00%; lookup 100.00%; ratio 0.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 7/10 (70.0%); ids: h001, h002, h004, h005, h008, h009, h010; Wrong-number 2/10 (20.0%); ids: h003, h006; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 1/10 (10.0%); ids: h007; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01388230; average latency: 5.9s; failed ids: h003, h006, h007
- Attempts > 1: 0/10 (0.00%)


## 21-12-2026 - Verifier benchmark summary (20261220T115345269284+0530.json)
- Verifier model: gemini-3.5-flash-lite; confusion matrix: {'correct': {'VERIFIED': 0, 'MISMATCH': 0, 'UNVERIFIABLE': 0}, 'wrong': {'VERIFIED': 0, 'MISMATCH': 0, 'UNVERIFIABLE': 0}}
- Catch rate on wrong answers: None; false-alarm rate on correct answers: None; unverifiable rate: None
- Added verifier cost: $0.00000000; added latency/question: 0.000s
- Dangerous cells: wrong/VERIFIED=[]; correct/MISMATCH=[]
- Text UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}; multi-row UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}
## 21-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: verifier-noclean
- Accuracy (all questions): 30.00%; excluding provider_error: 30.00% (provider_error count: 0); (3/10 questions); by category: aggregate 100.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; group_by 0.00%; ratio 0.00%; time_trend 0.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 3/10 (30.0%); ids: q001, q005, q010; Wrong-number 3/10 (30.0%); ids: q002, q003, q004; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 1/10 (10.0%); ids: q006; Sandbox-error 3/10 (30.0%); ids: q007, q008, q009; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.02651720; average latency: 16.0s; failed ids: q002, q003, q004, q006, q007, q008, q009
- Attempts > 1: 6/10 (60.00%)


## 21-12-2026 - Verifier benchmark summary (20261221T101516064699+0530.json)
- Verifier model: gemini-3.5-flash-lite; confusion matrix: {'correct': {'VERIFIED': 0, 'MISMATCH': 0, 'UNVERIFIABLE': 2}, 'wrong': {'VERIFIED': 0, 'MISMATCH': 0, 'UNVERIFIABLE': 3}}
- Catch rate on wrong answers: 0.0; false-alarm rate on correct answers: 0.0; unverifiable rate: 1.0
- Added verifier cost: $0.01246970; added latency/question: 13.015s
- Dangerous cells: wrong/VERIFIED=[]; correct/MISMATCH=[]
- Text UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}; multi-row UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}

## 21-12-2026 - Verifier benchmark summary (20261221T101516064699+0530.json)
- Verifier model: gemini-3.5-flash-lite; confusion matrix: {'correct': {'VERIFIED': 0, 'MISMATCH': 0, 'UNVERIFIABLE': 2}, 'wrong': {'VERIFIED': 0, 'MISMATCH': 0, 'UNVERIFIABLE': 3}}
- Catch rate on wrong answers: 0.0; false-alarm rate on correct answers: 0.0; unverifiable rate: 1.0
- Added verifier cost: $0.00000000; added latency/question: 4.600s
- Dangerous cells: wrong/VERIFIED=[]; correct/MISMATCH=[]
- Text UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}; multi-row UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}

## 21-12-2026 - Verifier benchmark summary (20261221T101516064699+0530.json)
- Verifier model: gemini-3.5-flash-lite; confusion matrix: {'correct': {'VERIFIED': 0, 'MISMATCH': 0, 'UNVERIFIABLE': 0}, 'wrong': {'VERIFIED': 0, 'MISMATCH': 1, 'UNVERIFIABLE': 0}}
- Catch rate on wrong answers: 1.0; false-alarm rate on correct answers: None; unverifiable rate: 0.0
- Added verifier cost: $0.00097590; added latency/question: 13.803s
- Dangerous cells: wrong/VERIFIED=[]; correct/MISMATCH=[]
- Text UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}; multi-row UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}

## 21-12-2026 - Verifier benchmark summary (20261221T101516064699+0530.json)
- Verifier model: gemini-3.5-flash-lite; confusion matrix: {'correct': {'VERIFIED': 2, 'MISMATCH': 0, 'UNVERIFIABLE': 0}, 'wrong': {'VERIFIED': 0, 'MISMATCH': 2, 'UNVERIFIABLE': 1}}
- Claims: 5; statuses: {'VERIFIED': 2, 'MISMATCH': 2, 'UNVERIFIABLE': 1, 'NOT_RUN': 0}; cached claims: 1
- Catch rate on wrong answers: 0.6666666666666666; false-alarm rate on correct answers: 0.0; unverifiable rate: 0.2
- Added verifier cost: $0.00393520; added latency/question: 4.478s
- Dangerous cells: wrong/VERIFIED=[]; correct/MISMATCH=[]
- Text UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}; multi-row UNVERIFIABLE share: {'unverifiable': 0, 'total': 0, 'share': None}
## 21-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: vtest-noclean
- Accuracy (all questions): 30.00%; excluding provider_error: 30.00% (provider_error count: 0); (3/10 questions); by category: aggregate 0.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; group_by 0.00%; ratio 0.00%; time_trend 0.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 3/10 (30.0%); ids: q005, q008, q010; Wrong-number 2/10 (20.0%); ids: q002, q004; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 1/10 (10.0%); ids: q006; Sandbox-error 4/10 (40.0%); ids: q001, q003, q007, q009; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.03237140; average latency: 17.2s; failed ids: q001, q002, q003, q004, q006, q007, q009
- Attempts > 1: 8/10 (80.00%)

## 21-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: vtest-noclean
- Accuracy (all questions): 40.00%; excluding provider_error: 40.00% (provider_error count: 0); (4/10 questions); by category: aggregate 0.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; group_by 100.00%; ratio 0.00%; time_trend 0.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 4/10 (40.0%); ids: q002, q005, q008, q010; Wrong-number 1/10 (10.0%); ids: q004; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 5/10 (50.0%); ids: q001, q003, q006, q007, q009; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.02966930; average latency: 16.0s; failed ids: q001, q003, q004, q006, q007, q009
- Attempts > 1: 7/10 (70.00%)

## 21-12-2026 - Benchmark summary (variant: superstore_format_noise)
- Model: gemini-3.5-flash-lite; variant: superstore_format_noise; label: vtest-noclean
- Accuracy (all questions): 20.00%; excluding provider_error: 20.00% (provider_error count: 0); (2/10 questions); by category: aggregate 0.00%; distinct_count 100.00%; filtered_aggregate 0.00%; filtered_count 0.00%; group_by 0.00%; ratio 0.00%; time_trend 0.00%; top_k 0.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 2/10 (20.0%); ids: q005, q010; Wrong-number 4/10 (40.0%); ids: q002, q003, q004, q007; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 0/10 (0.0%); ids: none; Invalid-output 1/10 (10.0%); ids: q006; Sandbox-error 3/10 (30.0%); ids: q001, q008, q009; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.02806470; average latency: 15.3s; failed ids: q001, q002, q003, q004, q006, q007, q008, q009
- Attempts > 1: 6/10 (60.00%)

## 21-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: vtest-noclean
- Accuracy (all questions): 80.00%; excluding provider_error: 80.00% (provider_error count: 0); (8/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 0.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 0.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 8/10 (80.0%); ids: h001, h002, h004, h005, h006, h008, h009, h010; Wrong-number 1/10 (10.0%); ids: h003; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 1/10 (10.0%); ids: h007; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01413480; average latency: 6.6s; failed ids: h003, h007
- Attempts > 1: 0/10 (0.00%)

## 21-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: vtest-noclean
- Accuracy (all questions): 80.00%; excluding provider_error: 80.00% (provider_error count: 0); (8/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 0.00%; filtered_aggregate 100.00%; filtered_count 0.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 8/10 (80.0%); ids: h001, h002, h003, h004, h005, h008, h009, h010; Wrong-number 1/10 (10.0%); ids: h006; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 1/10 (10.0%); ids: h007; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01401480; average latency: 6.3s; failed ids: h006, h007
- Attempts > 1: 0/10 (0.00%)

## 21-12-2026 - Benchmark summary (variant: hr_format_noise)
- Model: gemini-3.5-flash-lite; variant: hr_format_noise; label: vtest-noclean
- Accuracy (all questions): 70.00%; excluding provider_error: 70.00% (provider_error count: 0); (7/10 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 0.00%; filtered_aggregate 100.00%; filtered_count 0.00%; group_ratio 100.00%; lookup 100.00%; ratio 0.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 7/10 (70.0%); ids: h001, h002, h004, h005, h008, h009, h010; Wrong-number 2/10 (20.0%); ids: h003, h006; Wrong-answer 0/10 (0.0%); ids: none; Wrongly-refused 1/10 (10.0%); ids: h007; Invalid-output 0/10 (0.0%); ids: none; Sandbox-error 0/10 (0.0%); ids: none; Provider-error 0/10 (0.0%); ids: none; Budget-stopped 0/10 (0.0%); ids: none
- Total cost: $0.01394480; average latency: 6.7s; failed ids: h003, h006, h007
- Attempts > 1: 0/10 (0.00%)


## 21-12-2026 - Combined verifier benchmark
- Files: 20261221T115000039658+0530-000001.json, 20261221T114853055509+0530-000001.json, 20261221T114750239552+0530-000001.json, 20261221T114637363367+0530-000001.json, 20261221T114403905960+0530-000001.json, 20261221T114123937656+0530-000001.json; confusion matrix: {'correct': {'VERIFIED': 23, 'MISMATCH': 0, 'UNVERIFIABLE': 0}, 'wrong': {'VERIFIED': 0, 'MISMATCH': 11, 'UNVERIFIABLE': 0}}; NOT_RUN questions: 26
- Catch rate: 1.0; false-alarm rate: 0.0; unverifiable rate: 0.0
- Cost: $0.01144370; cached claims: 24; latency/claim: 1.647s

## 21-12-2026 - Combined verifier benchmark
- Files: 20261221T115000039658+0530-000001.json, 20261221T114853055509+0530-000001.json, 20261221T114750239552+0530-000001.json, 20261221T114637363367+0530-000001.json, 20261221T114403905960+0530-000001.json, 20261221T114123937656+0530-000001.json; confusion matrix: {'correct': {'VERIFIED': 23, 'MISMATCH': 0, 'UNVERIFIABLE': 0}, 'wrong': {'VERIFIED': 0, 'MISMATCH': 11, 'UNVERIFIABLE': 0}}; no_figures questions: 26; NOT_RUN claims: 0; wrongly refused questions: 3
- Claims total: 34; distinct claims: 19; repeats collapsed: 15; distinct confusion matrix: {'correct': {'VERIFIED': 10, 'MISMATCH': 0, 'UNVERIFIABLE': 0}, 'wrong': {'VERIFIED': 0, 'MISMATCH': 9, 'UNVERIFIABLE': 0}}
- Catch rate: 1.0; false-alarm rate: 0.0; unverifiable rate: 0.0
- Cost: $0.00000000; cached claims: 34; latency/claim: 0.002s
## 21-12-2026 - Benchmark summary (variant: clean)
- Model: gemini-3.5-flash-lite; variant: clean; label: profile-fix-regression
- Accuracy (all questions): 95.00%; excluding provider_error: 100.00% (provider_error count: 1); (19/20 questions); by category: aggregate 100.00%; ambiguous 100.00%; comparison 100.00%; distinct_count 100.00%; filtered_aggregate 100.00%; filtered_count 100.00%; group_by 100.00%; group_ratio 100.00%; lookup 100.00%; ratio 100.00%; time_trend 100.00%; top_k 100.00%; unanswerable 100.00%
- Statuses (count/all questions, ids): Correct 19/20 (95.0%); ids: q002, q003, q004, q005, q006, q007, q008, q009, q010, h001, h002, h003, h004, h005, h006, h007, h008, h009, h010; Wrong-number 0/20 (0.0%); ids: none; Wrong-answer 0/20 (0.0%); ids: none; Wrongly-refused 0/20 (0.0%); ids: none; Invalid-output 0/20 (0.0%); ids: none; Sandbox-error 0/20 (0.0%); ids: none; Provider-error 1/20 (5.0%); ids: q001; Budget-stopped 0/20 (0.0%); ids: none
- Total cost: $0.02529080; average latency: 9.6s; failed ids: q001
- Attempts > 1: 0/20 (0.00%)

