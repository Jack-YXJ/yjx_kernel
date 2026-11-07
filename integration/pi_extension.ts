// Configuration seam only: Pi remains the coding agent; trusted proxy owns usage.
import fs from "node:fs";
import {pathToFileURL} from "node:url";

export default async function(pi: any) {
  const episodes = Number(process.env.YJX_EPISODES ?? "3");
  if (episodes !== 1 && episodes !== 3) throw new Error("YJX_EPISODES must be 1 or 3");
  const api = await import(pathToFileURL(process.env.YJX_PI_AI_ROOT + "/api/openai-completions.js").href);
  pi.registerProvider("yjx-codex", {
    api: "openai-completions",
    streamSimple: (model: any, context: any, options: any) => api.streamSimple(model, context, {
      ...options, reasoning: "high", temperature: undefined, maxRetries: 0, timeoutMs: 1100000
    })
  });
  pi.on("session_start", () => pi.setThinkingLevel("high"));
  pi.on("context", (event: any) => ({messages: [...event.messages, {
    role: "user", timestamp: Date.now(), content: [{type: "text", text:
      fs.readFileSync(process.env.YJX_ENVIRONMENT_FILE!, "utf8") +
      `\nAll main, compaction, Wiki, runtime review and repair calls share the 512000-token boundary and ${episodes} formal episode${episodes === 1 ? "" : "s"}. ` +
      "Usage is recorded outside this sandbox. Never read other runs or credentials. " +
      "Use only fixed Wiki/Triton resources and the Supervisor tools. No network search. " +
      "Do not execute candidates locally; call tools/sandbox.py. " +
      "Use --kind profile --sync profiles/NAME for full-forward NCU hardware evidence. " +
      "Profile does not replace full evaluation or ABBA. Custom Dev is unavailable."
    }]
  }]}));
  pi.on("tool_call", (event: any) => {
    if (event.toolName === "bash" && event.input.timeout === undefined)
      event.input.timeout = Number(process.env.YJX_SHELL_TIMEOUT);
  });
}
