(() => {
  const codes = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"];
  const now = () => performance.timeOrigin + performance.now();
  const slots = ms => Math.floor(ms / 100 + 0.5);
  let enabled = true, inflight = false, current = null, held = 0;
  let transitions = [], actions = [], actuator = null, nextCapture = null;
  enableModelTest();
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
      const started = now();
      const shot = await call("/capture", signal);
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
      document.title = `苔原快递 · 600 ms 模型 · 端到端 ${Math.round(received - started)} ms`;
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

  function frame() {
    if (enabled && mode === "title" && document.hasFocus()) start();
    if (ready() && !current) {
      keys.clear();
      current = { controller: new AbortController(), id: crypto.randomUUID(), sequence: 0, times: [], due: now() };
      transitions = [{ at: now(), mask: 0 }];
      void capture(current);
    } else if (!ready() && current) stop();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
