# Model providers

Articraft supports OpenAI, Anthropic, Gemini, OpenRouter, and direct DeepSeek. OpenAI is the default.

## Configure a provider

Set the API key for the provider that you want to use:

| Provider | API key | Default model | Reference images |
| --- | --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | `gpt-6-astra` | Yes |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-5` | Yes |
| Gemini | `GEMINI_API_KEY` | `gemini-3.6-flash` | Yes |
| OpenRouter | `OPENROUTER_API_KEY` | `nvidia/nemotron-3-ultra-550b-a55b:free` | No |
| DeepSeek | `DEEPSEEK_API_KEY` | `deepseek-flash` | Yes, Flash only |

You can put the key in `.env` or set it for one command. Do not commit API keys.

Select a provider with `--provider`:

```shell
ANTHROPIC_API_KEY=your_key_here uv run articraft \
  --provider anthropic "a folding chair"
```

## Select a model

OpenAI defaults to GPT-6 Astra with `high` reasoning effort. Select GPT-6 Sol
with `--model gpt-6-sol` or `ARTICRAFT_MODEL=gpt-6-sol`:

```shell
uv run articraft --model gpt-6-sol "a folding chair"
```

Both models use the Responses API over WebSockets. Articraft keeps a 272,000-token
working context budget and a 128,000-token output limit. Astra supports `low`,
`medium`, `high`, `xhigh`, and `max` reasoning effort. GPT-6 Sol also supports `none`.
See OpenAI's [Astra model documentation](https://developers.openai.com/api/docs/models/gpt-6-astra)
and [Sol model documentation](https://developers.openai.com/api/docs/models/gpt-6-sol).

Cost estimates use OpenAI's [standard token prices](https://developers.openai.com/api/docs/pricing),
including cached input and cache writes. GPT-5.6 Sol remains available with
`--model gpt-5.6-sol`; the `gpt-5.6` alias still selects GPT-5.6 Sol.

Select Claude Opus 5.5 with `--provider anthropic --model claude-opus-5-5`, or
set `ARTICRAFT_PROVIDER=anthropic` and `ARTICRAFT_ANTHROPIC_MODEL=claude-opus-5-5`:

```shell
uv run articraft --provider anthropic --model claude-opus-5-5 "a folding chair"
```

Opus 5.5 uses adaptive thinking by default. Articraft preserves its thinking blocks
between tool calls and uses a 272,000-token working context budget with a
128,000-token output limit. Cost estimates include its model-specific cache-read
rate and both five-minute and one-hour cache writes. See Anthropic's
[Opus 5.5 documentation](https://platform.claude.com/docs/en/models/opus-5-5/overview).

Use `--model` to replace the default model:

```shell
GEMINI_API_KEY=your_key_here uv run articraft \
  --provider gemini --model gemini-3.6-flash "a folding chair"
```

Articraft passes a custom model name to the selected provider. The provider returns an
error if it does not accept the name.

## Live model cost

The desktop **Cost** meter updates after each model response, including context summaries.
It uses published token rates for supported direct API models, including GPT-6 Luna, and
the charge returned by OpenRouter. The direct API estimates use the applicable published
rates for input, output, and cached tokens. A model outside the local pricing tables may
show zero even when the provider charges for the request.

See [OpenAI pricing](https://developers.openai.com/api/docs/pricing),
[Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing), and
[Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing). Gemini estimates
use the paid Standard tier.

## Use OpenRouter

OpenRouter accepts text prompts only. Do not pass `--image` with this provider.

Set `OPENROUTER_HTTP_REFERER` and `OPENROUTER_APP_TITLE` if you want OpenRouter attribution.
These values are optional.

OpenRouter reports token use and request cost when its API returns them. Articraft does not
keep a context window catalog for OpenRouter models.

Set `ARTICRAFT_OPENROUTER_CONTEXT_WINDOW_TOKENS` to the selected model's context window to
enable conversation compaction — the number is on the model's OpenRouter page, or in
`GET /api/v1/models` as `context_length`. Articraft replaces older turns with a compact
summary when the conversation approaches that budget, and the live interface shows context
use against it. When the value is unset, Articraft does not know the window and never
compacts. Values between 1 and 36383 are rejected.

The model's maximum output size is separate from its context window. If it is below
8192, set `ARTICRAFT_OPENROUTER_SUMMARY_MAX_OUTPUT_TOKENS` to that limit or lower.
This setting defaults to 8192 and must be positive. It caps summary requests only.
A smaller limit requested by the agent is still respected. It does not change ordinary
generation requests.

## Use DeepSeek directly

Create a [DeepSeek API key](https://platform.deepseek.com/api_keys) and add it to `.env`:

```dotenv
DEEPSEEK_API_KEY=your_deepseek_key
ARTICRAFT_PROVIDER=deepseek
ARTICRAFT_DEEPSEEK_MODEL=deepseek-flash
```

```shell
uv run articraft --no-tui --provider deepseek --model deepseek-flash \
  --effort high "Create an articulated desk lamp with two adjustable hinges."
```

Requests go directly to `https://api.deepseek.com/chat/completions`.
Reasoning defaults to `high`. Other effort levels are `low`, `max`, and `none`.
Flash accepts reference and tool images. `deepseek-v4-pro` accepts text only.
See the [model docs](https://api-docs.deepseek.com/quick_start/pricing/).

| Setting | Default |
| --- | --- |
| `ARTICRAFT_DEEPSEEK_REASONING_EFFORT` | `high` |
| `ARTICRAFT_DEEPSEEK_MAX_OUTPUT_TOKENS` | `32768` |
| `ARTICRAFT_DEEPSEEK_CONTEXT_WINDOW_TOKENS` | `1000000` (`0` disables compaction) |
| `ARTICRAFT_DEEPSEEK_MAX_ATTEMPTS` | `4` |
| `ARTICRAFT_DEEPSEEK_REQUEST_TIMEOUT_SECONDS` | `900` |

Tool turns preserve reasoning continuity. Summaries disable thinking and use at most 8192 output tokens.
Transient failures are retried. Authentication failures and truncated responses stop the request.
Cost estimates cover Flash, its legacy aliases, and V4 Pro. They use cache-hit,
cache-miss, and output usage and apply the ordinary weekday and weekend schedule
from [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing/).
DeepSeek also discounts Chinese public holidays, which can make the actual charge
lower than the displayed estimate.

## Use the Python API

Pass the same provider and model names to `generate()` or `generate_async()`:

```python
result = articraft.generate(
    "a folding chair",
    provider="anthropic",
    model="claude-sonnet-5",
)
```

The function checks the required API key before it starts the run.
