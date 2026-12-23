### Announcement 
Due to personal health reasons, Jontte (original owner) will no longer be able to maintain this project. I'll try to maintain this for the time being!

### Announcement 2
You may get Error 410 a lot while using this, I currently do not know why and am investigating. If you find out why, please tell me!

### If you forked before June 7, 2026, please pull the latest version — previous versions had an auth bypass and startup DDoS vulnerability.

### Reasoning officially works! Every model (that supports reasoning) works. To use reasoning, use the [optional environmental variables](#optional-environment-variables) section!


Hello, this is my first ever project on Github that I am making public. This is essentially just a translation layer between the API format that NVIDIA NIM uses to the format OpenAI uses. Jontte made this originally by building on a script from a Reddit guide. Over the time of a month he iterated on it, fixed problems, added auth, more models, and removed/replaced deprecated models.
These are the current available models for usage, and the use cases for all of them. 

### Why use this proxy?

Many frontends such as JanitorAI requires an OpenAI-compatible proxy to use NVIDIA NIM. SillyTavern can connect to NIM directly, but if you use **Lorebary** for prompts, lorebooks, or plugins, this proxy is necessary — Lorebary does not support NIM natively. Various other frontends that aren’t even related to RP may also not work with NIM.

### Legality

Yes, it's legal. It's just HTTP requests routed through your own proxy. You still need a valid NVIDIA API key and are subject to their rate limits. This is no different from using any other API gateway or reverse proxy.


### Requirements

Node.js 24+, a NVAPI/Nim API key, a deployment platform (though if you follow the guide below none of those should be a problem).

### Model Mapping

| Alias | Backend Model | Best For | Speed | Filters |
|---|---|---|---|---|
| `gpt-4-turbo` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Deep reasoning, coding, multimodal tasks & immersive RP | Fast | Low |
| `gpt-4` | `nvidia/nemotron-3-ultra-550b-a55b` | Complex reasoning, planning, coding & long-context tasks | Medium | Low |
| `gpt-3.5` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Multimodal reasoning & lightweight fallback | Fast | Low |
| `gpt-3.5o` | `nvidia/nemotron-3.5-lightning-30b-a3b` | General chat & fast lightweight tasks | Very Fast | Low |
| `inkling-mini` | `thinkingmachines/inkling-2-mini` | Lightweight multimodal general-purpose chat | Fast | Unknown (to me) |
| `inkling-small` | `thinkingmachines/inkling-2-small` | Multimodal general-purpose chat | Medium | Unknown (to me) |
| `qwen4` | `qwen/qwen4-35b-a3b` | Reasoning, coding, visual understanding & agentic tasks | Medium | High |
| `laguna` | `poolside/laguna-xs-2.1` | Coding, terminal tasks & long-horizon agents | Slow | Unknown (to me) |
| `bolt` | `nvidia/nemotron-3.5-bolt-e4b` | Lightweight reasoning, tool calling & agentic chat | Very Fast | Unknown (to me) |
| `gpt-4o` | `stepfun-ai/step-5-preview` | Coding, reasoning & complex tasks | Slow | High |
| `glm-flash` | `z-ai/glm-5.3-flash` | Fast general-purpose reasoning & chat | Slow | Medium-High |
| `m3.1` | `minimaxai/minimax-m3.1-flash` | Coding, computer use & agentic workflows | Slow | High |
| `kimi` | `moonshotai/kimi-k3.1-pro` | Deep reasoning, agentic coding & long-context tasks | Slow | High |

### Filter Guide

### Filter Guide

| If your use-case involves... | Avoid | Use instead |
|---|---|---|
| Dark themes, violence, mature content | `qwen4`, `gpt-4o`, `glm-flash`, `m3.1`, `kimi` | `gpt-4-turbo`, `gpt-4`, `gpt-3.5`, `gpt-3.5o` |
| Fast responses needed | `gpt-4o`, `glm-flash`, `m3.1`, `kimi`, `laguna` | `gpt-3.5o`, `bolt`, `gpt-3.5`, `inkling-mini` |
| Testing / very fast replies | — | `bolt`, `gpt-3.5o`, `inkling-mini` |
| Coding / Long horizon work | — | `laguna`, `gpt-4o`, `m3.1`, `kimi`, `qwen4` |


### Fallback Chain

If the primary model is unavailable or temporarily rate-limited, the proxy automatically attempts the following models in order:

1. `nvidia/nemotron-3.5-super-vl-120b-a12b` - Nemotron Super VL 120B
2. `nvidia/nemotron-3-ultra-550b-a55b` - Nemotron Ultra 550B
3. `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` - Nemotron Nano Omni 30B
4. `thinkingmachines/inkling-2-mini` - Inkling 2 Mini
5. `thinkingmachines/inkling-2-small` - Inkling 2 Small
6. `qwen/qwen4-35b-a3b` - Qwen 4 35B (chinese, may have filters)

The proxy skips models currently in cooldown and continues through the chain until a model successfully responds. If all fallback models fail, the request returns an error.

All fallbacks are non-Chinese-hosted aside from Qwen to avoid filter interruption mid-scene. These can be changed, but i found that these four work best as fallbacks.

### Auth Guide
I added auth middleware that wasn't present in the code I built upon. It uses an env var in your deployment. Use any secure string of 32+ characters, or generate one by hashing your NVAPI key. I recommend using an online hash tool or command to make a hash of your NVAPI key since the key is already complex as is, and a hash makes it more secure as it cannot be realistically reversed back to the NVAPI key. The first 32 characters of the hash are enough.
You can easily generate the hash with an online SHA-256 generator or any hash tool. Then make an env variable called "CLIENT_AUTH_KEY" and enter the first 32 characters of your hash into the variable (or any custom length over 16, or a custom key). Enter the hash into the API Key field in JanitorAI/SillyTavern.

### Proxy Setup Guide

Firstly head to https://build.nvidia.com/ and login/create an account. Then click your profile icon and navigate to "API keys". There you can generate an API key, and label it whatever you want. Save it immediately — you'll need to regenerate it if lost.

You *can* use basically any service that allows cloud deployments/VMs with a static IP, but I recommend Railway, Render, Vercel (which I personally use!).
and possibly Oracle if you are comfortable with SSH and value the freedom it gives, but Railway is the easiest to setup.
You need to login to Railway with your Github. **Fork the repo before deploying. I cannot see your env vars, but forking ensures your deployment is fully isolated!** This prevents me (or anyone) from seeing your deployment in Railway's dashboard or through github. I also recommend making sure deployments aren't visible on the frontpage.
After you have made a deployment, you need to wait around 3 minutes for it to finish deploying. Then go into the "variables" tab, and create an env var with the name "NIM_API_KEY", and enter your NVAPI key into the variable. Next in your deployment go to the settings page, and there the networking section. Generate a public URL for your deployment. This is necessary to access it. Now your proxy is ready.

### Important Information
You can check the status of your proxy with the "/health" endpoint, and a list of models with "/v1/models". These endpoints intentionally do not require the auth, so clients can verify connectivity before configuring auth.
Your actual chat endpoint is in "/v1/chat/completions", and is the one you use in Janitor AI/SillyTavern or whatever platform you use.
The client never sees your NVAPI key, which is why we don't use it as the auth, since the whole point of the auth configuration is so that your NVAPI key is not stored on your client.

### Optional Environment Variables

After deploying, you can set these in Railway's **Variables** tab (reasoning does not reliably work):

| Variable | Value | Effect |
|---|---|---|
| `SHOW_REASONING` | `true` | Shows model reasoning in `<thinking>` tags |
| `ENABLE_THINKING_MODE` | `true` | Sends thinking parameters to supported models |
| `DISCORD_WEBHOOK_URL` | Webhook URL | Alerts you when models fail validation |
| `SKIP_VALIDATION` | `true` | Disables startup model checks |
| `DEBUG_MODE` | `true` | Allows you to debug everything going on. |

Set to `false` or remove to disable. Changes apply without redeploying.

### Troubleshooting

| Problem | Likely Cause | Fix |
|---|---|---|
| "All models failed" error | NIM API key invalid, expired, or all available models failed | Regenerate your key at [build.nvidia.com](https://build.nvidia.com/) and check model availability |
| Very slow responses | Using larger models such as `gpt-4-turbo`, `gpt-4`, `gpt-4o`, `laguna`, or `kimi` | Switch to `bolt`, `gpt-3.5o`, or `inkling-mini` |
| Filter interrupts RP | Using models with stricter filters, such as `qwen4`, `gpt-4o`, `glm-flash`, `m3.1`, or `kimi` | Switch to a model marked Low filters, such as `gpt-4-turbo`, `gpt-4`, `gpt-3.5`, or `gpt-3.5o` |
| Model returns 404 | Model ID is unavailable, deprecated, or incorrectly mapped | Check the [NVIDIA NIM catalog](https://build.nvidia.com/) and update `MODEL_MAPPING` |
| Model returns 403 or 429 | Provider restrictions, rate limits, or temporary endpoint cooldown | Allow the fallback chain to run or try again later |
| 404 on `/v1/chat/completions` | Auth mismatch or incorrect endpoint URL | Verify `CLIENT_AUTH_KEY` matches between your proxy deployment and client |
| "Failed to fetch (unk)" / "A network error occurred" | JanitorAI cached an old proxy configuration after changing the URL or model | **Reload the page** so the updated configuration takes effect |
| Fallback model fails | Fallback model is unavailable or temporarily rate-limited | Check the NIM catalog and verify that the fallback model IDs are still available |


## Contributing

This is a personal project I am maintaining for my own use, but I'm happy if it helps others. If you spot a bug, want to suggest a model mapping, or have a small improvement, feel free to open an issue or PR. I’ll attempt to respond to you pretty fast, I can’t promise ultra-fast responses but I’ll do my best.

### What I'm open to
- Model mapping updates (NIM deprecates things constantly)
- Bug fixes
- Small feature additions that don't complicate the core flow
- Documentation improvements

### What I'm less likely to merge
- Major architectural changes.
- Features I don't personally use (harder for me to maintain)
- Anything that adds complexity without clear benefit

## Issues

Before opening an issue, check if it's already covered in the [Troubleshooting](#troubleshooting) section. If a model stopped working, it's probably deprecated by NVIDIA — check the [NIM catalog](https://build.nvidia.com/) first.

When reporting bugs, include:
- Which model alias you were using
- Whether streaming was enabled
- The error message (or "All models failed" if that's what you got)
- Your deployment platform (Railway, Render, etc.)

## Contact
Need to reach out faster? Add me on Discord, my username is - `Skywalker_1401`. I'll respond faster on Discord than Github.

## Disclaimer

I am not a professional developer. 
