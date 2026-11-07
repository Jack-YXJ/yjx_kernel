// Load through the real pinned Pi loader. No session/prompt/model/network request.
import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";
import {join} from "node:path";
import net from "node:net";
import http from "node:http";
import https from "node:https";
import fs from "node:fs";

const denied = () => { throw new Error("Network forbidden in offline Pi check"); };
globalThis.fetch = denied;
net.connect = net.createConnection = http.request = http.get = https.request = https.get = denied;
process.env.JITI_FS_CACHE = "false";
process.env.NODE_DISABLE_COMPILE_CACHE = "1";
process.env.PI_OFFLINE = "1";
delete process.env.YJX_BRIDGE_KEY;
const root = process.argv[2] || "/data/weiruiyang2024/yjx_kernel";
const piRoot = "/data/weiruiyang2024/starmind/.tools/pi-0.85.1/node_modules/@earendil-works/pi-coding-agent";
const sandbox = process.argv.includes("--sandbox");
if (sandbox) {
  assert.equal(fs.existsSync(root + "/runs"), false, "Other runs must be absent from managed sandbox");
  assert.equal(fs.existsSync(root + "/harness/evaluate.py"), false, "Evaluator source must be private");
  assert.equal(fs.existsSync("/data/weiruiyang2024/starmind/baseline/light.py"), false);
  assert.throws(() => fs.accessSync(piRoot + "/dist/cli.js", fs.constants.W_OK));
}
process.env.YJX_PI_AI_ROOT = piRoot + "/node_modules/@earendil-works/pi-ai/dist";
process.env.YJX_ENVIRONMENT_FILE = process.env.YJX_ENVIRONMENT_FILE || "/dev/null";
process.env.YJX_SHELL_TIMEOUT = "120";
const {loadExtensions} = await import(pathToFileURL(piRoot + "/dist/core/extensions/loader.js"));
const loaded = await loadExtensions([root + "/integration/pi_extension.ts"], root);
assert.equal(loaded.errors.length, 0, JSON.stringify(loaded.errors));
assert.equal(loaded.extensions.length, 1);
const provider = loaded.runtime.pendingProviderRegistrations.find(p => p.name === "yjx-codex");
assert.ok(provider);
assert.equal(provider.config.api, "openai-completions");
assert.equal(typeof provider.config.streamSimple, "function");
const {resolveConfigValue} = await import(pathToFileURL(piRoot + "/dist/core/resolve-config-value.js"));
const sentinel = "synthetic-offline-token-no-authority";
assert.equal(resolveConfigValue("$YJX_PROXY_TOKEN", {YJX_PROXY_TOKEN: sentinel}), sentinel);
assert.equal(resolveConfigValue("YJX_PROXY_TOKEN", {YJX_PROXY_TOKEN: sentinel}), "YJX_PROXY_TOKEN");
const extension = loaded.extensions[0];
let thinking;
loaded.runtime.setThinkingLevel = level => { thinking = level; };
for (const handler of extension.handlers.get("session_start") || []) await handler({});
assert.equal(thinking, "high");
const events = extension.handlers.get("context");
assert.equal(events.length, 1);
const context = await events[0]({messages: []});
assert.equal(context.messages.length, 1);
const episodes = Number(process.env.YJX_EPISODES ?? "3");
assert.ok(context.messages[0].content[0].text.includes(`${episodes} formal episode`));
assert.ok(!JSON.stringify(context).includes(sentinel));
assert.ok(!/\bC[0-3]\b|L1_P4[789]|preflight-sum/.test(JSON.stringify(context)));

// Compose the real models.json with the extension; credentials/catalogs stay in
// memory. The supplied fetch serves a synthetic protocol fixture, never HTTP.
process.env.YJX_PROXY_TOKEN = sentinel;
assert.ok(process.env.PI_CODING_AGENT_DIR, "Run via integration.check_native with its private Pi state");
const {ModelRuntime} = await import(pathToFileURL(piRoot + "/dist/core/model-runtime.js"));
const {AuthStorage} = await import(pathToFileURL(piRoot + "/dist/core/auth-storage.js"));
const {InMemoryCodingAgentModelsStore} = await import(pathToFileURL(piRoot + "/dist/core/models-store.js"));
const runtime = await ModelRuntime.create({
  modelsPath: join(process.env.PI_CODING_AGENT_DIR, "models.json"),
  credentials: AuthStorage.inMemory(), modelsStore: new InMemoryCodingAgentModelsStore(),
  allowModelNetwork: false
});
runtime.registerProvider(provider.name, provider.config);
assert.equal(runtime.getError(), undefined);
const model = runtime.getModel(provider.name, "gpt-6.1-sol");
assert.ok(model);
assert.equal(model.api, "openai-completions");
const auth = await runtime.getAuth(model);
assert.equal(auth.auth.apiKey, sentinel);
let payload, authorization, fetchCount = 0;
const syntheticFetch = async (input, init) => {
  fetchCount++;
  assert.equal(new URL(typeof input === "string" || input instanceof URL ? input : input.url).pathname,
    "/v1/chat/completions");
  payload = JSON.parse(init.body);
  authorization = new Headers(init.headers).get("authorization");
  const chunk = {id: "synthetic-offline-receipt", object: "chat.completion.chunk", created: 0,
    model: "gpt-6.1-sol", choices: [{index: 0, delta: {role: "assistant", content: "OFFLINE_FIXTURE"},
      finish_reason: "stop"}], usage: {prompt_tokens: 5, completion_tokens: 2, total_tokens: 7}};
  return new Response("data: " + JSON.stringify(chunk) + "\n\ndata: [DONE]\n\n",
    {headers: {"content-type": "text/event-stream"}});
};
const result = await runtime.streamSimple(model, {messages: context.messages}, {
  fetch: syntheticFetch, reasoning: "low", temperature: 0.4, maxTokens: 32
}).result();
assert.equal(fetchCount, 1);
assert.equal(result.stopReason, "stop");
assert.equal(result.usage.totalTokens, 7);
assert.equal(authorization, "Bearer " + sentinel);
assert.equal(payload.model, "gpt-6.1-sol");
assert.equal(payload.reasoning_effort, "high");
assert.equal(payload.temperature, undefined);
assert.equal(payload.max_completion_tokens, 32);
assert.equal(payload.stream_options.include_usage, true);
assert.ok(!JSON.stringify(payload).includes(sentinel));
console.log(JSON.stringify({status: "passed", loader: "Pi 0.85.1 loadExtensions",
  provider: provider.name, thinking, env_reference: true, context_labels_absent: true,
  episode_limit: episodes,
  jiti_fs_cache: false, node_compile_cache_disabled: true,
  composed_models_config: true, synthetic_stream_fixture: true, sandbox_mounts_checked: sandbox,
  network_or_model_called: false}));
