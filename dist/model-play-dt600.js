(() => {
  const codes = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"];
  const now = () => performance.timeOrigin + performance.now();
  const { capture: captureMode, mapSeed } = document.currentScript.dataset;
  const planElement = document.getElementById("live-benchmark-plan");
  const livePlan = planElement ? JSON.parse(planElement.textContent) : null;
  const liveRunID = livePlan ? crypto.randomUUID() : null;
  const snapshot = captureMode === "browser" ? document.createElement("canvas") : null;
  if (snapshot) {
    snapshot.width = 640;
    snapshot.height = 400;
  }
  const slots = ms => Math.floor(ms / 100 + 0.5);
  let enabled = true, inflight = false, current = null, held = 0;
  let transitions = [], actions = [], actuator = null, nextCapture = null;
  let liveTrial = null;
  const liveRows = [];
  if (!livePlan) enableModelTest();
  document.getElementById("primary").textContent = "开始延迟补偿试玩";

  function apply(mask) {
    if (mask === held) return;
    const previous = held;
    held = mask;
    transitions.push({ at: now(), mask });
    for (let i = 0; i < codes.length; i++) {
      const bit = 1 << i;
      if ((previous & bit) === (mask & bit)) continue;
      const type = mask & bit ? "keydown" : "keyup";
      window.dispatchEvent(new KeyboardEvent(type, { code: codes[i], key: codes[i], cancelable: true }));
    }
  }

  function stop() {
    current?.controller.abort();
    current = null;
    clearTimeout(actuator);
    clearTimeout(nextCapture);
    actions = [];
    apply(0);
    transitions = [];
  }

  function ready() {
    return enabled && mode === "playing" && !document.hidden && document.hasFocus();
  }

  function playQueue() {
    clearTimeout(actuator);
    if (!ready()) return;
    const time = now();
    while (actions.length && actions[0].at <= time) apply(actions.shift().mask);
    if (actions.length) actuator = setTimeout(playQueue, Math.max(0, actions[0].at - time));
  }

  function masksBetween(start, end) {
    return Array.from({ length: slots(end - start) }, (_, index) => {
      const sample = Math.min(end - 0.01, start + 100 * index + 50);
      return transitions.findLast(entry => entry.at <= sample)?.mask ?? 0;
    });
  }

  function captureGame() {
    const started = now();
    draw();
    const at = now();
    const photo = snapshot.getContext("2d");
    photo.imageSmoothingEnabled = false;
    photo.drawImage(ui.world, 0, 0, snapshot.width, snapshot.height);
    const bounds = ui.world.getBoundingClientRect();
    const scale = snapshot.width / bounds.width;
    for (const element of document.querySelectorAll("#route, .stats, .stats > *, .actions > button")) {
      const box = element.getBoundingClientRect();
      if (!box.width || !box.height) continue;
      const style = getComputedStyle(element);
      const x = (box.left - bounds.left) * scale, y = (box.top - bounds.top) * scale;
      const w = box.width * scale, h = box.height * scale;
      photo.beginPath();
      photo.roundRect(x, y, w, h, (parseFloat(style.borderRadius) || 0) * scale);
      photo.fillStyle = style.backgroundColor;
      photo.fill();
      if (parseFloat(style.borderTopWidth)) {
        photo.strokeStyle = style.borderTopColor;
        photo.lineWidth = parseFloat(style.borderTopWidth) * scale;
        photo.stroke();
      }
      if (element.matches(".stats")) continue;
      photo.font = `${style.fontWeight} ${parseFloat(style.fontSize) * scale}px ${style.fontFamily}`;
      photo.textBaseline = "middle";
      photo.textAlign = "center";
      photo.fillStyle = style.color;
      photo.fillText(element.id === "fullscreen" ? "⛶" : element.textContent.trim(), x + w / 2, y + h / 2);
    }
    const jpeg = snapshot.toDataURL("image/jpeg", .8).split(",")[1];
    return { at, jpeg, capture_ms: now() - started };
  }

  async function call(path, signal, payload) {
    const response = await fetch(path, {
      method: "POST", signal, headers: payload ? { "Content-Type": "application/json" } : {},
      body: payload ? JSON.stringify(payload) : undefined,
    });
    if (!response.ok) throw new Error(`Request ${path} failed: ${response.status}`);
    return response.json();
  }

  async function capture(state) {
    if (current !== state || !ready()) return;
    state.due += 300;
    while (state.due <= now()) state.due += 300;
    nextCapture = setTimeout(() => capture(state), Math.max(0, state.due - now()));
    if (inflight) return;
    inflight = true;
    try {
      const { signal } = state.controller;
      const shot = snapshot ? captureGame() : await call("/capture", signal);
      if (current !== state || !ready()) return;
      const gap = shot.at - state.times.at(-1);
      if (state.times.length && !(gap > 0 && slots(gap) >= 1 && slots(gap) <= 6)) {
        state.times = [];
      }
      state.times = [...state.times.slice(-4), shot.at];
      const history = state.times.slice(1).map((time, index) => masksBetween(state.times[index], time));
      const result = await call("/infer", signal, {
        session: state.id, sequence: state.sequence++, times: state.times, history, jpeg: shot.jpeg,
        capture_ms: shot.capture_ms,
      });
      if (current !== state || !ready()) return;
      if (result.captured_at_ms !== shot.at || result.step_ms !== 100 || result.steps.length !== 6 ||
          !result.steps.every(mask => Number.isInteger(mask) && mask >= 0 && mask < 16)) {
        throw new Error("Invalid timestamp or keyboard output");
      }
      const received = now();
      const delay = Math.max(0, received - shot.at);
      const expired = Math.floor(delay / 100);
      if (expired < 6) {
        const start = Math.max(received, shot.at + expired * 100);
        actions = actions.filter(action => action.at < start);
        actions.push(...result.steps.slice(expired).map((mask, index) => ({
          mask, at: Math.max(received, shot.at + (expired + index) * 100),
        })));
        playQueue();
      }
      const first = transitions.findLastIndex(entry => entry.at <= state.times[0]);
      if (first > 0) transitions.splice(0, first);
      const title = liveTrial ? `真机第 ${liveRows.length + 1}/${livePlan.trials.length} 局` : "600 ms 模型";
      document.title = `苔原快递 · ${title} · ${Math.round(delay)} ms`;
    } catch (error) {
      if (current === state && error.name !== "AbortError") {
        state.id = crypto.randomUUID();
        state.sequence = 0;
        state.times = [];
        console.error(error);
      }
    } finally {
      inflight = false;
    }
  }

  window.addEventListener("keydown", event => {
    if (event.code === "F8" && !event.repeat) {
      event.preventDefault();
      enabled = !enabled;
      if (!enabled) stop();
    } else if (event.isTrusted && enabled && codes.includes(event.code)) {
      event.preventDefault();
      event.stopImmediatePropagation();
    }
  }, true);
  window.addEventListener("keyup", event => {
    if (event.isTrusted && enabled && codes.includes(event.code)) event.stopImmediatePropagation();
  }, true);
  window.addEventListener("blur", stop);
  window.addEventListener("pagehide", stop);
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });

  function saveStageStart() {
    liveTrial.start = liveTrial.furthest = player.x;
    liveTrial.end = level.end;
  }

  function observeProgress() {
    liveTrial.furthest = Math.max(liveTrial.furthest, player.x);
  }

  function startLiveTrial() {
    const entry = livePlan.trials[liveRows.length];
    const id = BigInt(entry.sampling_seed).toString(16).padStart(32, "0");
    const session = [id.slice(0, 8), id.slice(8, 12), id.slice(12, 16), id.slice(16, 20), id.slice(20)].join("-");
    liveTrial = { seed: entry.seed, session, cleared: 0, ticks: 0, lastHit: null, finished: false };
    document.title = `苔原快递 · 真机第 ${liveRows.length + 1}/${livePlan.trials.length} 局`;
    time = 0;
    lag = 0;
    start(entry.seed, 8);
    saveStageStart();
  }

  function showLiveSummary(summary) {
    const title = `真机平均 ${summary.mean_score.toFixed(2)} 分`;
    show("benchmark-complete", title, "完成", () => {});
    ui.primary.hidden = true;
    const scores = document.createElement("p");
    scores.style.whiteSpace = "pre-line";
    scores.textContent = liveRows.map(row => `第 ${row.number} 局　${row.score.toFixed(2)} 分　${row.label}`)
      .concat(`过 ${summary.stages_cleared} 小关　全通 ${summary.full_clears} 局`,
              `掉坑 ${summary.pit_deaths}　撞死 ${summary.collision_deaths}　超时 ${summary.timeouts}`)
      .join("\n");
    ui.primary.before(scores);
    document.title = title;
  }

  async function endLiveTrial(outcome) {
    const trial = liveTrial;
    trial.finished = true;
    const part = Math.min(1, Math.max(0, (trial.furthest - trial.start) / (trial.end - trial.start)));
    const labels = {cleared: "三关全通", pit: "掉坑", collision: "撞死", time: "超时"};
    const row = {
      number: liveRows.length + 1, seed: trial.seed, outcome, label: labels[outcome],
      score: outcome === "cleared" ? 100 : 100 * (trial.cleared + part) / routes.length,
      cleared: trial.cleared, game_seconds: trial.ticks * STEP,
    };
    stop();
    if (mode === "playing") pause();
    try {
      const summary = await call("/live-result", undefined, {...row, run_id: liveRunID});
      liveRows.push(row);
      liveTrial = null;
      if (liveRows.length === livePlan.trials.length) showLiveSummary(summary);
    } catch (error) {
      show("benchmark-error", "保存分数失败，请看 CMD", "关闭", () => {});
      console.error(error);
    }
  }

  if (livePlan) {
    const gameFinish = finish;
    const gameHurt = hurt;
    const gameTick = tick;
    finish = function () {
      observeProgress();
      liveTrial.cleared++;
      if (liveTrial.cleared === routes.length) void endLiveTrial("cleared");
      else {
        gameFinish();
        saveStageStart();
      }
    };
    hurt = function (fall) {
      observeProgress();
      liveTrial.lastHit = fall ? "pit" : "collision";
      return gameHurt(fall);
    };
    tick = function (dt) {
      if (!liveTrial || liveTrial.finished) return;
      liveTrial.ticks++;
      gameTick(dt);
      if (liveTrial.finished) return;
      observeProgress();
      if (mode === "lost") void endLiveTrial(liveTrial.lastHit);
      else if (liveTrial.ticks >= Math.round(livePlan.seconds_per_trial / STEP)) void endLiveTrial("time");
    };
  }

  function frame() {
    if (enabled && document.hasFocus()) {
      if (livePlan) {
        if (!liveTrial && !inflight && liveRows.length < livePlan.trials.length) startLiveTrial();
      } else if (mode === "title") {
        if (mapSeed) start(Number(mapSeed), 8);
        else start();
      }
    }
    if (ready() && !current) {
      keys.clear();
      current = { controller: new AbortController(), id: liveTrial?.session ?? crypto.randomUUID(),
        sequence: 0, times: [], due: now() };
      transitions = [{ at: now(), mask: 0 }];
      void capture(current);
    } else if (!ready() && current) stop();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
