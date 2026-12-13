# Public OpenAI API experience on notebook port 6666

Date: 2026-12-13, Asia/Shanghai.

The public HTTPS endpoint serves an authenticated OpenAI-compatible text-chat API and a small browser chat page.

- Web: https://c-2130966537216475138.[REDACTED_HOST]:58043/
- Base URL: https://c-2130966537216475138.[REDACTED_HOST]:58043/v1
- Served model name: qwen4
- Internal public-service port: 6666
- Loopback model backend: 127.0.0.1:8101
- APIServer PID: 8205; gateway PID: 719.

## Runtime

The backend retains the validated BF16 TP2, FP32 GDN state, one-token MTP, max_num_seqs=1, max_model_len=8192, gpu_memory_utilization=0.92, split-K and Triton GDN settings. Requests queue behind the active generation.

The installed vLLM build does not include a native Qwen4 renderer. The initial startup with the reference tokenizer failed chat requests with HTTP 400 because no default Jinja template was configured. The experience launcher therefore selects the checkpoint's supplied tokenizer-compat directory and its chat_template.jinja. A CPU tokenizer check confirmed the expected 248045/248046 message-control IDs and an off-mode assistant generation prefix. No tensor files or operator implementations were changed.

A small config.json metadata copy from the checkpoint root was added to tokenizer-compat for vLLM config discovery. tools/start_openai_experience.py recreates that metadata if missing.

The first boot encountered cold NFS library and checkpoint reads. A temporary, two-reader helper warmed only currently mapped weight shards through bounded read buffers and the OS file cache; it created no duplicate checkpoint. The second backend startup used the corrected tokenizer configuration. Ordinary generation requests and frontend authentication were then rechecked.

## Access controls

Credentials are generated once into /root/private_data/q4tmp/openai_experience_6666/access.json, mode 0600, outside Git. The gateway exposes authenticated /v1 routes, a public static page and readiness endpoint. Other backend routes, including /invocations, are not forwarded. The backend binds only to loopback and also receives VLLM_API_KEY.

The Windows client configuration is C:\Users\admin\.codex\private\qwen4-openai-6666.json. Neither the API key nor other credentials are included in this report or the repository.

## Verified behavior

| Check | Result |
| --- | --- |
| Public HTTPS page, certificate verification enabled | 200; expected page |
| JavaScript syntax from the actually served page | node --check passed |
| Public /v1/models without API key | 401 |
| Public /invocations POST | 404 |
| Public /health | 200 |
| Public /v1/models with API key | 200; qwen4; 8192 context |
| Public nonstream /v1/chat/completions | 200; coherent Chinese introduction; finish_reason=stop |
| Internal chat and SSE through the gateway | Both replied with the requested readiness sentence |
| Public SSE text completion | Returned integers 1 through 30, 55 nonempty content events, [DONE] received |
| Incremental public SSE delivery | 2060.9 ms between first and final content events |
| Launcher invoked while service is already running | Safe no-op; no duplicate model load |
| Python syntax/import preflight | Passed for gateway and launcher |

The measured first-content delay of the public SSE validation was 4297.0 ms; this is a single functional validation request after startup, not a steady-state latency or throughput benchmark. Startup/autotuning events are preserved in the backend log.

The local Windows proxy at 127.0.0.1:9674 caused timeouts to this endpoint. A direct connection succeeded. Validation and the local demo bypass the proxy only for their own HTTP client; system proxy settings were not modified.

## Operation

From /root/private_data/q4main:

```sh
nohup python3 tools/start_openai_experience.py > /root/private_data/q4tmp/openai_experience_6666/startup.log 2>&1 < /dev/null &
```

The launcher preserves the API key across restarts and refuses duplicate occupied ports. Notebook public mapping may change after a platform restart; the browser page computes its Base URL from its actual external address.

Evidence: /root/private_data/q4tmp/openai_experience_6666/verification.json, verification.log, tokenizer_check.log, backend.log, gateway.log, read_ahead.log and read_ahead_chat.log. The rejected initial chat-template startup is retained as backend_no_chat_template.log. The Windows public stream receipt is public_api_stream_receipt.json in the local workspace.

## Automatic tool calling follow-up

The client reported HTTP 400 for tool_choice=auto because the initial launcher did not enable automatic tools. The launcher now adds --enable-auto-tool-choice --tool-call-parser qwen3_xml. This existing parser matches the XML function/parameter syntax in the supplied Qwen4 compatibility template; the model remains Qwen4. No tools or tool_choice parameters were removed from client requests.

A CPU-only fixture confirmed multiply(a=6,b=7), preserving integer types. The actual public HTTPS integration then returned a multiply tool call, accepted the client-produced result 42 in a tool message, and answered 42. A separate streaming request emitted multiply(a=8,b=9) across four tool-call delta events, ended with finish_reason=tool_calls and DONE. A plain-chat regression replied OK. The post-restart internal gateway chat and SSE checks also passed.

Evidence: q4tmp/openai_experience_6666/tool_parser_preflight.json and public_tool_receipt.json. The local reproducible client is verify_qwen4_tools.py. A later independent client request still returned HTTP 400; the original auto-tool failure is fixed, and updated client error details were requested to classify any separate parameter issue.
