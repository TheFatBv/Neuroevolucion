(function () {
    "use strict";

    var DEFAULT_WIDTH = 600;
    var GROUND_BOTTOM_Y = 140;
    var TREX_WIDTH = 44;
    var INITIAL_SPEED = 6.0;
    var MAX_SPEED = 13.0;

    var ACTIVATIONS = {
        tanh: function (z) {
            return Math.tanh(z);
        },
        relu: function (z) {
            return z > 0 ? z : 0;
        },
        sigmoid: function (z) {
            var clamped = Math.max(-60, Math.min(60, z));
            return 1.0 / (1.0 + Math.exp(-clamped));
        }
    };

    function createRandomModel() {
        var weights = [];
        for (var i = 0; i < 21; i++) {
            weights.push(Math.random() * 2 - 1);
        }
        return {
            input_size: 3,
            hidden_size: 4,
            output_size: 1,
            hidden_activation: "tanh",
            output_activation: "sigmoid",
            threshold: 0.5,
            weights: weights
        };
    }

    function forwardMLP(model, inputs) {
        var inSize = model.input_size || 3;
        var hidSize = model.hidden_size || 4;
        var outSize = model.output_size || 1;
        var w = model.weights;
        var hidFn = ACTIVATIONS[model.hidden_activation || "tanh"] || ACTIVATIONS.tanh;
        var outFn = ACTIVATIONS[model.output_activation || "sigmoid"] || ACTIVATIONS.sigmoid;

        var nW1 = inSize * hidSize;
        var nW2 = hidSize * outSize;
        var b1Offset = nW1 + nW2;
        var b2Offset = b1Offset + hidSize;

        var hidden = new Array(hidSize);
        for (var j = 0; j < hidSize; j++) {
            var sum = w[b1Offset + j];
            var rowOffset = j * inSize;
            for (var i = 0; i < inSize; i++) {
                sum += w[rowOffset + i] * inputs[i];
            }
            hidden[j] = hidFn(sum);
        }

        var outSum = w[b2Offset];
        for (var h = 0; h < hidSize; h++) {
            outSum += w[nW1 + h] * hidden[h];
        }
        return outFn(outSum);
    }

    function extractInputs(runner) {
        var obstacles = runner.horizon && runner.horizon.obstacles ? runner.horizon.obstacles : [];
        var trexX = runner.tRex ? runner.tRex.xPos : 50;
        var nextObs = null;

        for (var i = 0; i < obstacles.length; i++) {
            var obs = obstacles[i];
            if ((obs.xPos + obs.width) >= trexX) {
                nextObs = obs;
                break;
            }
        }

        var x1 = 1.0;
        var x2 = 0.0;
        if (nextObs) {
            var dist = nextObs.xPos - (trexX + TREX_WIDTH);
            x1 = Math.max(0.0, Math.min(1.0, dist / DEFAULT_WIDTH));
            x2 = Math.max(0.0, Math.min(1.0, (GROUND_BOTTOM_Y - nextObs.yPos) / 100.0));
        }

        var speedSpan = MAX_SPEED - INITIAL_SPEED;
        var x3 = Math.max(0.0, Math.min(1.0, (runner.currentSpeed - INITIAL_SPEED) / speedSpan));
        return [x1, x2, x3];
    }

    var state = {
        model: createRandomModel(),
        modelName: "RNA Aleatoria (sin entrenar)",
        autopilot: true,
        autoRestart: false
    };

    function setStatus(text) {
        var el = document.getElementById("status-banner");
        if (el) {
            el.textContent = text;
        }
    }

    function updateTelemetry(inputs, yhat, shouldJump, runner) {
        var x1El = document.getElementById("val-x1");
        var x2El = document.getElementById("val-x2");
        var x3El = document.getElementById("val-x3");
        var yEl = document.getElementById("val-yhat");
        var actEl = document.getElementById("val-action");
        var scoreEl = document.getElementById("val-score");

        if (x1El) x1El.textContent = inputs[0].toFixed(3);
        if (x2El) x2El.textContent = inputs[1].toFixed(3);
        if (x3El) x3El.textContent = inputs[2].toFixed(3);
        if (yEl) yEl.textContent = yhat.toFixed(3);
        if (actEl) {
            actEl.textContent = shouldJump ? "SALTAR" : "CORRER";
            actEl.className = "metric-value " + (shouldJump ? "badge-jump" : "badge-run");
        }
        if (scoreEl && runner) {
            var score = Math.round(Math.ceil(runner.distanceRan || 0) * 0.025);
            var hi = Math.round(Math.ceil(runner.highestScore || 0) * 0.025);
            scoreEl.textContent = score + " / " + hi;
        }
    }

    function loadPreset(presetKey) {
        if (presetKey === "random") {
            state.model = createRandomModel();
            state.modelName = "RNA Aleatoria (sin entrenar)";
            setStatus("Activo: " + state.modelName + ".");
            return;
        }

        var path = presetKey === "pso" ? "../results/best_pso_mlp.json" : "../results/best_ga_mlp.json";
        var label = presetKey === "pso" ? "Mejor PSO" : "Mejor GA";
        fetch(path, { cache: "no-store" })
            .then(function (resp) {
                if (!resp.ok) {
                    throw new Error("HTTP " + resp.status);
                }
                return resp.json();
            })
            .then(function (data) {
                state.model = data;
                state.modelName = label + " (" + path + ")";
                setStatus("Modelo cargado: " + state.modelName + " [" +
                    data.input_size + "-" + data.hidden_size + "-" + data.output_size + ", " +
                    data.hidden_activation + "].");
            })
            .catch(function () {
                setStatus("No se pudo cargar " + path + " vía fetch. Sirve el proyecto con `python -m http.server` o usa 'Cargar JSON manual'.");
            });
    }

    function triggerGameStart() {
        var runner = window.Runner && window.Runner.instance_;
        if (!runner) return;

        if (runner.crashed) {
            runner.restart();
            return;
        }
        if (runner.playing) {
            runner.stop();
            runner.restart();
            return;
        }
        if (!runner.playing) {
            runner.playing = true;
            runner.update();
            if (runner.tRex && !runner.tRex.jumping) {
                runner.tRex.startJump(runner.currentSpeed);
            }
        }
    }

    // Prevent audio template errors and full-screen arcade-mode takeover in viewer
    if (window.Runner && window.Runner.prototype) {
        if (!document.getElementById("audio-resources")) {
            window.Runner.prototype.loadSounds = function () {};
        }
        window.Runner.prototype.setArcadeMode = function () {};

        var STEP_MS = 1000.0 / 60.0;
        var realNowFn = window.performance && window.performance.now
            ? window.performance.now.bind(window.performance)
            : function () { return Date.now(); };
        var lastRealTime = null;
        var accumulator = 0.0;
        var simTime = null;

        function withFixedNow(virtualNow, fn, ctx, args) {
            if (!window.performance || typeof window.performance.now !== "function") {
                return fn.apply(ctx, args);
            }
            var origNow = window.performance.now;
            try {
                window.performance.now = function () { return virtualNow; };
                return fn.apply(ctx, args);
            } finally {
                window.performance.now = origNow;
            }
        }

        function runAutopilotStep(runner) {
            if (
                state.autopilot &&
                runner.playing &&
                runner.activated &&
                !runner.crashed &&
                !runner.playingIntro
            ) {
                var inputs = extractInputs(runner);
                var yhat = forwardMLP(state.model, inputs);
                var threshold = typeof state.model.threshold === "number" ? state.model.threshold : 0.5;
                var shouldJump = yhat >= threshold;

                if (shouldJump) {
                    if (runner.tRex && !runner.tRex.jumping && !runner.tRex.ducking) {
                        runner.tRex.startJump(runner.currentSpeed);
                    }
                } else if (runner.tRex && runner.tRex.jumping) {
                    runner.tRex.endJump();
                }

                updateTelemetry(inputs, yhat, shouldJump, runner);
            }
        }

        var origUpdate = window.Runner.prototype.update;
        window.Runner.prototype.update = function () {
            if (!this.playing || this.crashed || this.playingIntro) {
                lastRealTime = null;
                accumulator = 0.0;
                simTime = null;
                return origUpdate.apply(this, arguments);
            }

            var realNow = realNowFn();
            if (lastRealTime === null) {
                lastRealTime = realNow;
                simTime = realNow;
                accumulator = STEP_MS;
            } else {
                var realDelta = Math.min(100.0, Math.max(0.0, realNow - lastRealTime));
                lastRealTime = realNow;
                accumulator += realDelta;
            }

            this.updatePending = false;
            if (accumulator < STEP_MS) {
                this.scheduleNextUpdate();
                return;
            }

            while (accumulator >= STEP_MS && this.playing && !this.crashed) {
                accumulator -= STEP_MS;
                this.time = simTime;
                simTime += STEP_MS;
                runAutopilotStep(this);
                withFixedNow(simTime, origUpdate, this, arguments);
            }

            if (this.crashed) {
                var finalScore = Math.round(Math.ceil(this.distanceRan || 0) * 0.025);
                setStatus("Partida terminada (marcador: " + finalScore + ") — " + state.modelName + ".");
                if (state.autoRestart) {
                    var self = this;
                    setTimeout(function () {
                        if (self.crashed && state.autoRestart) {
                            self.restart();
                        }
                    }, 400);
                }
            }
        };
    }

    document.addEventListener("DOMContentLoaded", function () {
        var presetEl = document.getElementById("model-preset");
        var btnStart = document.getElementById("btn-start");
        var btnRandom = document.getElementById("btn-new-random");
        var chkAutopilot = document.getElementById("chk-autopilot");
        var chkAutoRestart = document.getElementById("chk-autorestart");
        var fileInput = document.getElementById("file-model");

        if (presetEl) {
            presetEl.addEventListener("change", function () {
                loadPreset(presetEl.value);
            });
            loadPreset(presetEl.value);
        }

        if (btnStart) {
            btnStart.addEventListener("click", triggerGameStart);
        }

        if (btnRandom) {
            btnRandom.addEventListener("click", function () {
                if (presetEl) presetEl.value = "random";
                loadPreset("random");
            });
        }

        if (chkAutopilot) {
            chkAutopilot.addEventListener("change", function () {
                state.autopilot = chkAutopilot.checked;
            });
        }

        if (chkAutoRestart) {
            chkAutoRestart.addEventListener("change", function () {
                state.autoRestart = chkAutoRestart.checked;
            });
        }

        if (fileInput) {
            fileInput.addEventListener("change", function (evt) {
                var file = evt.target.files && evt.target.files[0];
                if (!file) return;
                var reader = new FileReader();
                reader.onload = function (e) {
                    try {
                        var parsed = JSON.parse(e.target.result);
                        if (!Array.isArray(parsed.weights)) {
                            throw new Error("El archivo no contiene 'weights'.");
                        }
                        state.model = parsed;
                        state.modelName = file.name;
                        setStatus("Modelo cargado desde archivo: " + file.name);
                    } catch (err) {
                        setStatus("Error al leer JSON: " + err.message);
                    }
                };
                reader.readAsText(file);
            });
        }

        loadExperimentalSummary();
    });

    function renderTable(tableEl, headers, rows) {
        if (!tableEl) return;
        tableEl.textContent = "";

        var thead = document.createElement("thead");
        var headRow = document.createElement("tr");
        headers.forEach(function (h) {
            var th = document.createElement("th");
            th.textContent = h;
            headRow.appendChild(th);
        });
        thead.appendChild(headRow);
        tableEl.appendChild(thead);

        var tbody = document.createElement("tbody");
        rows.forEach(function (row) {
            var tr = document.createElement("tr");
            row.forEach(function (cell) {
                var td = document.createElement("td");
                td.textContent = String(cell);
                tr.appendChild(td);
            });
            tbody.appendChild(tr);
        });
        tableEl.appendChild(tbody);
    }

    function loadExperimentalSummary() {
        var statusEl = document.getElementById("results-status");
        var tablesEl = document.getElementById("results-tables");
        var chartsEl = document.getElementById("charts-grid");
        var algTable = document.getElementById("table-algorithms");
        var baTable = document.getElementById("table-before-after");

        fetch("../results/summary.json", { cache: "no-store" })
            .then(function (resp) {
                if (!resp.ok) {
                    throw new Error("HTTP " + resp.status);
                }
                return resp.json();
            })
            .then(function (summary) {
                var ga = summary.algorithms.GA;
                var pso = summary.algorithms.PSO;
                var ba = summary.before_after;
                var cfg = summary.config || {};

                renderTable(
                    algTable,
                    ["Metaheurística", "GA", "PSO"],
                    [
                        ["Ejecuciones", ga.runs, pso.runs],
                        ["Mejor aptitud", ga.best_fitness.toFixed(2), pso.best_fitness.toFixed(2)],
                        ["Aptitud promedio", ga.mean_fitness.toFixed(2), pso.mean_fitness.toFixed(2)],
                        ["Desv. estándar", ga.std_fitness.toFixed(2), pso.std_fitness.toFixed(2)],
                        ["Eval. al 95%", ga.mean_convergence_evals_95pct.toFixed(1), pso.mean_convergence_evals_95pct.toFixed(1)],
                        ["Tiempo prom. (s)", ga.mean_time_seconds.toFixed(2), pso.mean_time_seconds.toFixed(2)]
                    ]
                );

                renderTable(
                    baTable,
                    ["Prueba (5 semillas)", "Antes", "Después (GA)", "Después (PSO)"],
                    [
                        [
                            "Marcador (canvas)",
                            Math.round(ba.random.mean_canvas_score || (ba.random.mean_distance * 0.025)),
                            Math.round(ba.ga.mean_canvas_score || (ba.ga.mean_distance * 0.025)),
                            Math.round(ba.pso.mean_canvas_score || (ba.pso.mean_distance * 0.025))
                        ],
                        [
                            "Distancia (px)",
                            ba.random.mean_distance.toFixed(1),
                            ba.ga.mean_distance.toFixed(1),
                            ba.pso.mean_distance.toFixed(1)
                        ],
                        [
                            "Obstáculos",
                            ba.random.mean_obstacles.toFixed(2),
                            ba.ga.mean_obstacles.toFixed(2),
                            ba.pso.mean_obstacles.toFixed(2)
                        ],
                        [
                            "Supervivencia (s)",
                            ba.random.mean_survival_seconds.toFixed(2),
                            ba.ga.mean_survival_seconds.toFixed(2),
                            ba.pso.mean_survival_seconds.toFixed(2)
                        ],
                        [
                            "Aptitud",
                            ba.random.mean_fitness.toFixed(2),
                            ba.ga.mean_fitness.toFixed(2),
                            ba.pso.mean_fitness.toFixed(2)
                        ]
                    ]
                );

                if (statusEl) {
                    statusEl.textContent =
                        "Entrenamiento: " + (cfg.runs || 5) + " corridas, presupuesto " +
                        (cfg.eval_budget || 900) + " evals, tope entrenamiento " +
                        (cfg.max_ticks || 10000) + " ticks; prueba hasta " +
                        (cfg.test_max_ticks || cfg.max_ticks || 10000) + " ticks.";
                }
                if (tablesEl) tablesEl.style.display = "grid";
                if (chartsEl) chartsEl.style.display = "grid";
            })
            .catch(function () {
                if (statusEl) {
                    statusEl.textContent =
                        "No se pudo cargar ../results/summary.json. Ejecuta `python -m src.experiments` y sirve el proyecto con `python -m http.server`.";
                }
            });
    }
})();
