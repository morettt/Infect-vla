(() => {
  const originalFinish = finish;
  const originalHurt = hurt;
  const codes = { "上": "ArrowUp", "下": "ArrowDown", "左": "ArrowLeft", "右": "ArrowRight" };
  const trapNames = {
    retracting: "升降尖刺", sliding: "横移尖刺", crusher: "下砸石块",
    pendulum: "摆锤", burst: "喷火口", triggered: "触发落石",
  };
  const longWaitTicks = Math.round(1.2 / STEP);
  let held = new Set();
  let trial;
  let previousPixels, previousHud;

  function startStage() {
    const obstacles = [];
    for (let i = 1; i < level.land.length; i++) {
      const from = level.land[i - 1][1], to = level.land[i][0];
      const ledges = level.ledges.filter(([x, y, w]) => x >= from && x + w <= to).length;
      const moving = (level.shuttles ?? []).some(p => p.left >= from && p.right + p.w <= to);
      const kind = moving ? "移动平台坑" : ledges === 2 ? "双平台坑" : ledges === 1 ? "单平台坑" : "直跳坑";
      obstacles.push({ kind, from, to, pit: true });
    }
    for (const trap of traps) {
      obstacles.push({ kind: trapNames[trap.kind], from: trap.left, to: trap.right + trap.w });
    }
    for (const spike of spikes) {
      obstacles.push({ kind: "固定尖刺", from: spike.x, to: spike.x + spike.w });
    }
    for (const enemy of enemies) {
      obstacles.push({ kind: "巡逻敌人", from: enemy.left, to: enemy.right + enemy.w });
    }
    const row = { number: index + 1, start: player.x, end: level.end, furthest: player.x, obstacles };
    trial.stages.push(row);
  }

  function observe() {
    const row = trial.stages.at(-1);
    row.furthest = Math.max(row.furthest, player.x);
    if (trial.firstMove === null && Math.abs(player.x - row.start) >= 4) trial.firstMove = trial.ticks;
    for (const obstacle of row.obstacles) {
      if (player.x + player.w >= obstacle.from - 95) obstacle.reached = true;
      if (obstacle.reached && player.x >= obstacle.to &&
          (!obstacle.pit || (player.grounded && player.y + player.h === FLOOR))) obstacle.passed = true;
    }
  }

  finish = function () {
    observe();
    trial.cleared++;
    if (trial.cleared === routes.length) {
      trial.reason = "cleared";
      return;
    }
    originalFinish();
    startStage();
  };
  hurt = function (fall) {
    observe();
    if (fall) trial.falls++;
    else trial.hits++;
    originalHurt(fall);
  };

  function apply(step) {
    const next = new Set(step.map(key => codes[key]));
    for (const code of held) {
      if (!next.has(code)) window.dispatchEvent(new KeyboardEvent("keyup", { code }));
    }
    for (const code of next) {
      if (!held.has(code)) window.dispatchEvent(new KeyboardEvent("keydown", { code, cancelable: true }));
    }
    held = next;
  }

  function result() {
    const current = trial.stages.at(-1);
    const part = Math.min(1, Math.max(0, (current.furthest - current.start) / (current.end - current.start)));
    const obstacles = {};
    for (const stage of trial.stages) {
      for (const obstacle of stage.obstacles) {
        const total = obstacles[obstacle.kind] ??= { reached: 0, passed: 0 };
        total.reached += Number(Boolean(obstacle.reached));
        total.passed += Number(Boolean(obstacle.passed));
      }
    }
    return {
      seed: trial.seed, reason: trial.reason, game_seconds: trial.ticks * STEP,
      score: 100 * Math.min(1, (trial.cleared + part) / routes.length),
      cleared: trial.cleared, falls: trial.falls, collision_hits: trial.hits,
      empty_action_seconds: trial.emptyTicks * STEP,
      long_wait_seconds: trial.longWait * STEP, long_wait_count: trial.longWaitCount,
      longest_wait_seconds: trial.longest * STEP,
      time_to_first_move_seconds: trial.firstMove === null ? null : trial.firstMove * STEP,
      stage: current.number, progress: trial.cleared === routes.length ? 1 : part, obstacles,
    };
  }

  function* advanceTicks(steps) {
    const startTicks = trial.ticks;
    const fullyEmpty = steps.every(segment => segment.length === 0);
    for (const segment of steps) {
      if (trial.reason) break;
      apply(segment);
      for (let n = 0; n < Math.round(.1 / STEP) && !trial.reason; n++) {
        trial.ticks++;
        if (segment.length === 0) trial.emptyTicks++;
        time += STEP;
        tick(STEP);
        if (trial.reason) break;
        if (mode === "lost") trial.reason = "lost";
        else observe();
        if (!trial.reason && trial.ticks >= trial.limit) trial.reason = "time";
        yield;
      }
    }
    if (fullyEmpty) {
      const duration = trial.ticks - startTicks;
      const before = trial.emptyRun;
      trial.emptyRun += duration;
      trial.longest = Math.max(trial.longest, trial.emptyRun);
      if (before >= longWaitTicks) {
        trial.longWait += duration;
      } else if (trial.emptyRun >= longWaitTicks) {
        trial.longWaitCount++;
        trial.longWait += trial.emptyRun;
      }
    } else {
      trial.emptyRun = 0;
    }
    if (trial.reason) {
      apply([]);
      return result();
    }
    draw();
    return null;
  }

  window.benchmark = {
    begin(seed, seconds, allowNewSeed = false) {
      if (!allowNewSeed && !BENCHMARK_SEEDS.has(seed)) throw Error("Unknown benchmark seed");
      held = new Set();
      previousPixels = previousHud = undefined;
      keys.clear();
      modelTest = false;
      time = 0;
      trial = { seed, limit: Math.round(seconds / STEP), ticks: 0, cleared: 0, falls: 0, hits: 0,
                reason: null, stages: [], emptyTicks: 0, emptyRun: 0,
                longWait: 0, longWaitCount: 0, longest: 0, firstMove: null };
      start(seed, 8);
      startStage();
      draw();
    },
    unchangedPicture() {
      const pixels = new Uint32Array(ctx.getImageData(0, 0, W, H).data.buffer);
      const hud = [ui.route.textContent, ui.coins.textContent, ui.hearts.textContent].join("/");
      const same = previousPixels?.length === pixels.length && previousHud === hud &&
        pixels.every((value, i) => value === previousPixels[i]);
      previousPixels = pixels;
      previousHud = hud;
      return same;
    },
    advance(steps) {
      const ticks = advanceTicks(steps);
      let next = ticks.next();
      while (!next.done) next = ticks.next();
      return next.value;
    },
    advanceTicks,
  };
})();
