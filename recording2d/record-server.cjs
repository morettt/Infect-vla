const { createServer } = require("node:http");
const { execFile, spawn } = require("node:child_process");
const { createInterface } = require("node:readline");
const fs = require("node:fs/promises");
const path = require("node:path");
const host = "127.0.0.1";
const port = 37632;
const origin = `http://${host}:${port}`;
const output = path.join(__dirname, "..", "train-data-storage-folder-new");
const images = path.join(output, "images");
const data = path.join(output, "data.json");
const runs = path.join(output, "runs.jsonl");
const assets = {
  "/": ["index.html", "text/html; charset=utf-8"],
  "/index.html": ["index.html", "text/html; charset=utf-8"],
  "/style.css": ["style.css", "text/css; charset=utf-8"],
  "/game.js": ["game.js", "text/javascript; charset=utf-8"],
  "/recording.js": ["recording.js", "text/javascript; charset=utf-8"],
};
function createScreenCapture(onFrame, onFailure) {
  const python = spawn("python", ["-u", path.join(__dirname, "capture-screen.py")], {
    windowsHide: true,
    stdio: ["pipe", "pipe", "inherit"],
  });
  let failure;

  function fail(error) {
    if (failure) return;
    failure = error;
    onFailure(error);
  }

  python.on("error", fail);
  python.on("exit", code => fail(new Error("Screen capture stopped: " + code)));
  python.stdin.on("error", fail);
  createInterface({ input: python.stdout }).on("line", line => {
    let result;
    try {
      result = JSON.parse(line);
    } catch (error) {
      fail(error);
      python.kill();
      return;
    }
    onFrame(result);
  });

  return command => {
    if (failure) throw failure;
    python.stdin.write(JSON.stringify(command) + "\n");
  };
}

async function appendRun(run) {
  await fs.mkdir(output, { recursive: true });
  await fs.appendFile(runs, JSON.stringify(run) + "\n");
}

async function start() {
  const rows = JSON.parse(await fs.readFile(data, "utf8").catch(error => {
    if (error.code !== "ENOENT") throw error;
    return "[]";
  }));
  if (!Array.isArray(rows)) throw new Error("data.json 应当是 JSON 数组");
  let index = 0;
  const existing = await fs.readdir(images).catch(error => {
    if (error.code !== "ENOENT") throw error;
    return [];
  });
  for (const name of existing) {
    if (/^\d+\.(png|jpe?g)$/i.test(name)) index = Math.max(index, Number(path.parse(name).name));
  }
  let pending = Promise.resolve();
  let capture;
  let nextCaptureId = 0;
  const screenshots = new Map();
  const streams = new Map();
  const frameTiming = new Map();

  function closeCapture(segment, error) {
    const stream = streams.get(segment);
    if (!stream) return;
    streams.delete(segment);
    stream.end(JSON.stringify({ done: true, error }) + "\n");
  }

  function releaseScreenshots(segment) {
    for (const [id, shot] of screenshots) {
      if (shot.segment === segment) screenshots.delete(id);
    }
  }

  function receiveCapture(message) {
    const { segment, at, jpeg, done, error } = message;
    if (done) {
      closeCapture(segment, error);
      if (error) capture({ op: "stop", segment });
      return;
    }
    const stream = streams.get(segment);
    if (!stream || stream.destroyed) return;
    const id = ++nextCaptureId;
    const shot = { at, segment, jpeg: Buffer.from(jpeg, "base64") };
    screenshots.set(id, shot);
    stream.write(JSON.stringify({ id, at }) + "\n");
  }

  async function writeFrame(label, jpeg) {
    if (index === 0) await fs.mkdir(images, { recursive: true });
    const name = `${String(++index).padStart(8, "0")}.jpg`;
    const { 时间戳, ...actions } = label;
    const image = path.join(images, name);
    await fs.writeFile(image, jpeg, { flag: "wx" });
    rows.push({ "图片": `images/${name}`, "时间戳": 时间戳, ...actions });
    try {
      await fs.writeFile(data + ".tmp", "[\n" + rows.map(row => JSON.stringify(row)).join(",\n") + "\n]\n");
      await fs.rename(data + ".tmp", data);
    } catch (error) {
      rows.pop();
      await fs.unlink(image).catch(console.error);
      throw error;
    }
    const timing = frameTiming.get(label.录制局) ?? { segment: null, last: null, intervals: [] };
    if (timing.segment === label.录制段) timing.intervals.push(时间戳 - timing.last);
    timing.segment = label.录制段;
    timing.last = 时间戳;
    frameTiming.set(label.录制局, timing);
  }

  const server = createServer(async (req, res) => {
    try {
      const pathname = new URL(req.url, origin).pathname;
      if (req.method === "GET" && Object.hasOwn(assets, pathname)) {
        const [name, type] = assets[pathname];
        const content = await fs.readFile(path.join(__dirname, "..", "dist", name));
        res.writeHead(200, { "Content-Type": type, "Cache-Control": "no-store" }).end(content);
        return;
      }
      if (req.method !== "POST" || req.headers.origin !== origin) {
        res.writeHead(404).end();
        return;
      }
      if (req.url === "/record-run") {
        const run = JSON.parse(decodeURIComponent(req.headers["x-run-data"] ?? "null"));
        if (run?.event === "death") {
          if (typeof run.id !== "string" || !Number.isInteger(run.seed) ||
              !Number.isFinite(run.at) || ![1, 2, 3].includes(run.stage) ||
              ![1, 2].includes(run.count) || run.respawned !== (run.count === 1)) {
            res.writeHead(400).end("Invalid recording death");
            return;
          }
          await appendRun(run);
          console.log("seed=%d stage=%d death=%d at=%d", run.seed, run.stage, run.count, run.at);
          res.writeHead(204).end();
          return;
        }
        if (!run || typeof run.id !== "string" || !Number.isInteger(run.seed) ||
            !Number.isInteger(run.frames) || run.frames < 0 || run.frames > 300 ||
            !Number.isFinite(run.ended_at) ||
            !["dead", "cleared", "frame_limit", "restart", "closed"].includes(run.reason)) {
          res.writeHead(400).end("Invalid recording run");
          return;
        }
        await appendRun(run);
        const intervals = frameTiming.get(run.id)?.intervals ?? [];
        frameTiming.delete(run.id);
        intervals.sort((a, b) => a - b);
        const p95 = intervals.length ? intervals[Math.ceil(intervals.length * .95) - 1] + " ms" : "N/A";
        const regular = intervals.filter(ms => ms >= 280 && ms <= 320).length;
        const share = intervals.length ? `${(100 * regular / intervals.length).toFixed(1)}% (${regular}/${intervals.length})` : "N/A";
        console.log("seed=%d frames=%d reason=%s P95=%s 280–320ms=%s", run.seed, run.frames, run.reason, p95, share);
        res.writeHead(204).end();
        return;
      }
      const segment = req.headers["x-capture-segment"];
      if (req.url === "/capture-start") {
        const limit = Number(req.headers["x-capture-limit"]);
        if (typeof segment !== "string" || !Number.isInteger(limit) || limit < 1 || limit > 300 || streams.size) {
          res.writeHead(400).end("Invalid or overlapping capture session");
          return;
        }
        capture({ op: "start", segment, limit });
        streams.set(segment, res);
        res.writeHead(200, { "Content-Type": "application/x-ndjson", "Cache-Control": "no-store" });
        res.flushHeaders();
        res.on("close", () => {
          if (streams.get(segment) !== res) return;
          streams.delete(segment);
          releaseScreenshots(segment);
          try { capture({ op: "stop", segment }); } catch (error) { console.error(error); }
        });
        return;
      }
      if (req.url === "/capture-stop" || req.url === "/capture-release") {
        if (req.url === "/capture-stop") capture({ op: "stop", segment });
        else releaseScreenshots(segment);
        res.writeHead(204).end();
        return;
      }
      if (req.url !== "/record-frame") {
        res.writeHead(404).end();
        return;
      }
      const encoded = req.headers["x-frame-data"];
      if (!encoded) {
        res.writeHead(400).end("Missing frame data");
        return;
      }
      const label = JSON.parse(decodeURIComponent(encoded));
      if (!Number.isFinite(label.时间戳) || label.按键分段?.length !== 3 || !Array.isArray(label.按键)) {
        res.writeHead(400).end("Invalid frame data");
        return;
      }
      const id = Number(req.headers["x-capture-id"]);
      const screenshot = screenshots.get(id);
      if (!screenshot || screenshot.at !== label.时间戳 || screenshot.segment !== `${label.录制局}:${label.录制段}`) {
        res.writeHead(400).end("Screenshot unavailable");
        return;
      }
      screenshots.delete(id);
      const saved = pending.then(() => writeFrame(label, screenshot.jpeg));
      pending = saved.catch(() => {});
      await saved;
      res.writeHead(204).end();
    } catch (error) {
      console.error(error);
      res.writeHead(500).end("Frame could not be saved");
    }
  });

  const open = () => {
    if (process.argv.includes("--open")) execFile("explorer.exe", [origin], () => {});
  };
  server.listen(port, host, () => {
    capture = createScreenCapture(receiveCapture, error => {
      for (const segment of streams.keys()) closeCapture(segment, error.message);
      console.error(error);
    });
    console.log(`录制页面 ${origin}`);
    console.log(`数据目录 ${output}`);
    open();
  });
}

start().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
