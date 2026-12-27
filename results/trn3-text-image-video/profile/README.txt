Muse-Glimmer-30B on SGLang (plugin 6bbd0ef), one-user server, TP16 on 4 trn3 devices, node ip-192-168-192-9.
This is the blog's profiling recipe. Two server launches were needed, because a server started with the
SGLANG_NEURON_PROFILE_SERVE_* window refuses /start_profile (HTTP 500, logged in logs/1_window_server.log).

Start here
  summary.txt                  Busy time of each engine during the profiled decode steps, in plain text.

To look at (screenshots)
  system_trace.perfetto        System trace of the chat request (one rank). Open https://ui.perfetto.dev and drag the
                               file in. The page reads it locally in the browser; nothing is uploaded.
  decode.perfetto.gz           Device trace of 4 decode steps on rank 0. Open the same way at ui.perfetto.dev (it
                               reads .gz directly). It is 1.2 GB unpacked, so it loads slowly; use Chrome.

The recipe's outputs
  decode.neff                  The decode graph that ran in the window.
  decode_profile.ntff          Its device profile (rank 0, 4 decode steps from step 16).
  decode_summary.json          neuron-explorer view ... --output-format summary-json
  decode_parquet/              neuron-explorer view ... --output-format parquet --ignore-event-trace
                               (Instruction.parquet is the instruction table; open with DuckDB or pandas).
  tmp_profile_system_trace/    What /start_profile and /stop_profile wrote to /tmp/profile: one folder for each of the
                               16 ranks. Open a folder with: neuron-explorer view -d <folder>
  serve_window_raw/            What the decode window wrote, untouched (the NTFF plus the NEFFs it copied).

Logs (each command with its output)
  logs/1_window_launch_console.log    launch with the window, start_profile, request, stop_profile
  logs/2_neuron_explorer_views_console.log   summary-json, parquet, perfetto commands
  logs/3_system_launch_console.log    launch without the window, start_profile, request, stop_profile
  logs/4_system_perfetto_console.log  the system trace's perfetto conversion
  logs/*_server.log                   the server logs of both launches

Note: the parquet command started neuron-explorer's view server by itself, listening on 127.0.0.1 inside the pod.
The parquet files were already written, and the server was stopped right away.
Other files in this folder (lmhead_*, noiodge_*, p16k, p32k) come from earlier work, not this run.
