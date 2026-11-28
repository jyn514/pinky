# Pinky

Pinky serves Inkling 2 Mini to Pi over loopback on Apple Silicon. It uses the
`inkling` Rust library from a sibling `../erisinky` checkout.
Download the `Inkling-2-Mini-Q4_K_M.gguf` weights separately and place the file
under `models/` before starting the server.

```sh
cargo run --release --locked -- serve-pi --model ./models/Inkling-2-Mini-Q4_K_M.gguf --context-limit 32768
```

Add this provider to Pi's `models.json` and select `inkling/inkling-2-mini`.

```json
{
  "providers": {
    "inkling": {
      "baseUrl": "http://127.0.0.1:8910/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": {
        "sendSessionAffinityHeaders": true,
        "sessionAffinityFormat": "openai-nosession"
      },
      "models": [
        {
          "id": "inkling-2-mini",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 32768,
          "maxTokens": 4096
        }
      ]
    }
  }
}
```

Pi runs tools. Pinky retains inference state for requests with session affinity
and caches cartridges for complete `read` results in `.pi-ikv/` by default.
Before advancing a retained session, Pinky saves its mutable state to the pool's
temporary swap file. If the client disconnects, Pinky restores that state when
its pool resources are still intact, so the next request can reuse its exact
token prefix. A changed transcript or failed checkpoint or restore causes replay.
Use `--cache-dir PATH` to choose a directory or `--no-ikv` to disable cartridges.
Raw sparse prefill processes up to 256 input tokens per GPU chunk.
The example's `maxTokens` value is a Pi output cap; reaching it ends a reply with
`length`, which Pi displays as a truncated response. Choose a cap that leaves
room for both the input and output within `contextWindow`.

`src/ikv.rs` comes from the `inkling-ikv` Pi server implementation based on
`ab18bc6d7a9e3e7bb5f237dd9853fc71407801ae` and the previously verified server
patch. The companion exposes its cartridge routines as a binary-internal module.
