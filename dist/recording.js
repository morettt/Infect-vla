const gameRecorder = (() => {
  const keys = { ArrowUp: "上", ArrowDown: "下", ArrowLeft: "左", ArrowRight: "右" };
  const stepMs = 100;
  const enabled = location.origin === "http://127.0.0.1:37632";
  const held = new Set();
  const maxFrames = 300;
  const usedSeeds = new Set();
  let run, segment, lastSegmentAt = 0, captureControl = Promise.resolve(), failed = false;
  let framesFlushed = Promise.resolve(), logs = Promise.resolve();

  function begin(seed, version) {
    if (!enabled || failed) return;
    usedSeeds.add(seed);
    run = { id: crypto.randomUUID(), seed, version, startedAt: Date.now(), requested: 0, saved: 0,
      flushes: [], deathsByStage: new Map() };
  }

  function resume() {
    if (!run || failed || segment) return;
    const id = lastSegmentAt = Math.max(Date.now(), lastSegmentAt + 1);
    segment = { id, recording: run, initial: new Set(), events: [], frame: null,
      stoppedAt: Infinity, saving: framesFlushed, headers: { "X-Capture-Segment": `${run.id}:${id}` } };
    startCapture(segment);
  }

  function key(code, down, repeat = false) {
    const name = keys[code];
    if (!run || failed || !Object.hasOwn(keys, code)) return;
    if (!segment && down && !repeat) {
      resume();
    }
    if (!segment || held.has(name) === down) return;
    if (down) held.add(name);
    else held.delete(name);
    segment.events.push({ at: Date.now(), name, down });
  }

  function makeLabel(run, at, until) {
    const steps = [new Set(), new Set(), new Set()];
    const events = [];
    let index = 0;
    const { initial } = run;

    function apply(event) {
      if (event.down) initial.add(event.name);
      else initial.delete(event.name);
    }

    function mark(from, to) {
      for (const [i, step] of steps.entries()) {
        const start = at + i * stepMs;
        const end = start + stepMs;
        if (Math.max(start, from) < Math.min(end, to)) {
          for (const key of initial) step.add(key);
        }
      }
    }

    while (index < run.events.length && run.events[index].at < at) apply(run.events[index++]);
    const initialKeys = [...initial].sort();
    let cursor = at;
    while (index < run.events.length && run.events[index].at < until) {
      const event = run.events[index++];
      mark(cursor, event.at);
      apply(event);
      cursor = event.at;
      events.push({ "相对毫秒": event.at - at, "键名": event.name, "动作": event.down ? "按下" : "松开" });
    }
    mark(cursor, until);
    run.events.splice(0, index);

    const label = {
      "时间戳": at,
      "录制段": run.id,
      "关卡种子": run.recording.seed,
      "关卡版本": run.recording.version,
      "录制局": run.recording.id,
      "时长毫秒": until - at,
      "截图来源": "屏幕",
      "截图时按住": initialKeys,
      "按键分段": steps.map(step => [...step].sort()),
      "按键": events,
    };
    return label;
  }

  async function request(url, headers) {
    const response = await fetch(url, { method: "POST", keepalive: true, headers });
    if (!response.ok) throw new Error(await response.text());
    return response;
  }

  function report(error) {
    if (failed) return;
    failed = true;
    console.error(error);
    window.alert("屏幕录制失败。请检查启动窗口，然后重新打开录制版。");
  }

  function saveFrame(run, shot, stopAt) {
    if (!shot) return;
    run.saving = run.saving.then(async () => {
      if (failed) return;
      const until = Math.min(stopAt, run.stoppedAt);
      if (until <= shot.at) return;
      const label = makeLabel(run, shot.at, until);
      await request("/record-frame", {
        "X-Capture-Id": String(shot.id),
        "X-Frame-Data": encodeURIComponent(JSON.stringify(label)),
      });
      run.recording.saved++;
    }).catch(report);
  }

  async function readCapture(current, response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let remainder = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("Screen capture stream ended without a completion marker");
      const lines = (remainder + decoder.decode(value, { stream: true })).split("\n");
      remainder = lines.pop();
      for (const line of lines) {
        const shot = JSON.parse(line);
        if (shot.error) throw new Error(shot.error);
        if (shot.done) return;
        if (shot.at >= current.stoppedAt) continue;
        current.recording.requested++;
        saveFrame(current, current.frame, shot.at);
        current.frame = shot;
      }
    }
  }

  function startCapture(current) {
    const opened = captureControl.then(() => {
      const limit = maxFrames - current.recording.requested;
      if (failed || limit <= 0 || current.stoppedAt !== Infinity) return;
      current.started = true;
      return request("/capture-start", { ...current.headers, "X-Capture-Limit": String(limit) });
    });
    captureControl = opened.then(() => {}).catch(report);
    current.done = opened.then(response => response && readCapture(current, response)).catch(report);
  }

  function capture() {
    // The game loop only checks the frame limit. Python schedules and captures each picture.
    return Boolean(segment && !failed && run.requested >= maxFrames);
  }

  function pause() {
    if (!segment) return;
    const current = segment;
    current.stoppedAt = Date.now();
    segment = undefined;
    held.clear();
    const stopped = captureControl.then(async () => {
      if (current.started) await request("/capture-stop", current.headers);
      await current.done;
    });
    captureControl = stopped.catch(report);
    framesFlushed = stopped.then(async () => {
      saveFrame(current, current.frame, current.stoppedAt);
      await current.saving;
      if (current.started) await request("/capture-release", current.headers);
    }).catch(report);
    current.recording.flushes.push(framesFlushed);
  }

  function death(stage) {
    if (!run) return false;
    const count = (run.deathsByStage.get(stage) ?? 0) + 1;
    run.deathsByStage.set(stage, count);
    const event = {
      event: "death", id: run.id, seed: run.seed, stage, count,
      at: Date.now(), respawned: count === 1,
    };
    logs = logs.then(() => request("/record-run", {
      "X-Run-Data": encodeURIComponent(JSON.stringify(event)),
    })).catch(report);
    return count >= 2;
  }

  function end(reason) {
    if (!run) return;
    const finished = run;
    const endedAt = Date.now();
    pause();
    run = undefined;
    logs = logs.then(() => Promise.all(finished.flushes)).then(() => request("/record-run", {
      "X-Run-Data": encodeURIComponent(JSON.stringify({
        id: finished.id, seed: finished.seed, version: finished.version,
        started_at: finished.startedAt, ended_at: endedAt,
        frames: finished.saved, reason, dead: reason === "dead",
      })),
    })).catch(report);
  }

  if (enabled) document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });

  return {
    begin, key, capture, pause, death, end,
    get enabled() { return enabled && !failed; },
    get waiting() { return Boolean(run && !failed && !segment); },
    usedSeed: seed => usedSeeds.has(seed),
  };
})();
