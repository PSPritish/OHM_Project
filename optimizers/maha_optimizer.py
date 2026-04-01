import numpy as np
import copy


class MAHAOptimizer:
    def __init__(
        self,
        search_space,
        pop_size=10,
        max_iter=20,
        verbose=True,
        window_size=24,
    ):
        self.search_space = search_space
        self.n = pop_size
        self.max_iter = max_iter
        self.verbose = verbose
        self.window_size = window_size

        self.valid_co_values = [
            int(co) for co in self.search_space["co"] if self._is_valid_co(int(co))
        ]
        if not self.valid_co_values:
            raise ValueError("No valid 'co' values for the current window_size/pooling setup")

        self.memory_unit = {}
        self.population = [self._random_config() for _ in range(self.n)]
        self.fitness_scores = [0.0] * self.n

        # Tracking
        self.eval_calls = 0
        self.cache_hits = 0
        self.new_trains = 0

    def _random_config(self):
        """Generates a random architecture from the search space."""
        co = np.random.choice(self.valid_co_values)
        de = np.random.choice(self.search_space["de"])
        return {
            "co": co,
            "de": de,
            "f": [np.random.choice(self.search_space["f"]) for _ in range(co)],
            "u": [np.random.choice(self.search_space["u"]) for _ in range(de)],
            "b": np.random.choice(self.search_space["b"]),
            "d": float(np.random.choice(self.search_space["d"])),
            "k": int(np.random.choice(self.search_space["k"])),
            "l": float(np.random.choice(self.search_space["l"])),
        }

    def _dict_to_tuple(self, config):
        """Converts dict to a hashable tuple for the memory cache."""
        return (
            config["co"],
            config["de"],
            tuple(config["f"]),
            tuple(config["u"]),
            config["b"],
            config["d"],
            config["k"],
            config["l"],
        )

    def optimize(self, evaluator):
        print("Starting MAHA Optimization...")

        # Initial Population Evaluation
        for i in range(self.n):
            self.fitness_scores[i] = self._eval_with_memory(
                self.population[i], evaluator
            )

        # Main MH Loop
        for iteration in range(self.max_iter):
            print(f"--- Iteration {iteration+1}/{self.max_iter} ---")

            # Simulated Foraging (Simplified for Discrete HPs)
            for i in range(self.n):
                # We simulate Guided/Territorial foraging by mutating the current config
                candidate = self._mutate_config(self.population[i])
                candidate_fitness = self._eval_with_memory(candidate, evaluator)

                # Greedy selection
                if candidate_fitness > self.fitness_scores[i]:
                    self.population[i] = candidate
                    self.fitness_scores[i] = candidate_fitness

            best_idx = np.argmax(self.fitness_scores)
            print(f"Best Fitness so far: {self.fitness_scores[best_idx]:.4f}")

        best_idx = int(np.argmax(self.fitness_scores))
        return self.population[best_idx], self.fitness_scores[best_idx]

    def _eval_with_memory(self, config, evaluator):
        """Algorithm 1 from the paper: Check memory before evaluating."""
        self.eval_calls += 1
        config_key = self._dict_to_tuple(config)

        if config_key in self.memory_unit:
            self.cache_hits += 1
            cached = self.memory_unit[config_key]
            if self.verbose:
                print(
                    f"[Eval {self.eval_calls:03d}] CACHE HIT  "
                    f"fitness={cached['fitness']:.4f} acc={cached['accuracy']:.2f} "
                    f"params={cached['params']}"
                )
            return cached["fitness"]

        # If not in memory, train it
        self.new_trains += 1
        if self.verbose:
            print(f"[Eval {self.eval_calls:03d}] TRAIN NEW  config={config}")

        if not self._is_valid_config(config):
            fitness = -1e9
            self.memory_unit[config_key] = {
                "fitness": fitness,
                "accuracy": 0.0,
                "params": 10**12,
            }
            if self.verbose:
                print(
                    f"[Eval {self.eval_calls:03d}] INVALID (pool collapse) config={config}"
                )
            return fitness

        acc, params = evaluator.evaluate_config(config)
        fitness = evaluator.calculate_fitness(acc, params)

        self.memory_unit[config_key] = {
            "fitness": fitness,
            "accuracy": acc,
            "params": params,
        }

        if self.verbose:
            print(
                f"[Eval {self.eval_calls:03d}] TRAIN DONE "
                f"fitness={fitness:.4f} acc={acc:.2f} params={params}"
            )

        return fitness

    def _mutate_config(self, config):
        """Mutates hyperparameters (including architecture) to explore search space."""
        new_config = copy.deepcopy(config)
        keys_to_mutate = np.random.choice(
            ["co", "de", "f", "u", "b", "d", "k", "l"],
            size=np.random.randint(1, 3),
            replace=False,
        )

        for k in keys_to_mutate:
            if k == "co":
                new_config["co"] = int(np.random.choice(self.valid_co_values))
                curr = list(new_config.get("f", []))
                while len(curr) < new_config["co"]:
                    curr.append(int(np.random.choice(self.search_space["f"])))
                new_config["f"] = curr[: new_config["co"]]
            elif k == "de":
                new_config["de"] = int(np.random.choice(self.search_space["de"]))
                curr = list(new_config.get("u", []))
                while len(curr) < new_config["de"]:
                    curr.append(int(np.random.choice(self.search_space["u"])))
                new_config["u"] = curr[: new_config["de"]]
            elif k == "f":
                if new_config["f"]:
                    idx = np.random.randint(0, len(new_config["f"]))
                    new_config["f"][idx] = int(np.random.choice(self.search_space["f"]))
            elif k == "u":
                if new_config["u"]:
                    idx = np.random.randint(0, len(new_config["u"]))
                    new_config["u"][idx] = int(np.random.choice(self.search_space["u"]))
            elif k == "b":
                new_config["b"] = int(np.random.choice(self.search_space["b"]))
            elif k == "d":
                new_config["d"] = float(np.random.choice(self.search_space["d"]))
            elif k == "k":
                new_config["k"] = int(np.random.choice(self.search_space["k"]))
            elif k == "l":
                new_config["l"] = float(np.random.choice(self.search_space["l"]))

        if not self._is_valid_config(new_config):
            return config
        return new_config

    def _is_valid_config(self, config, window_size=24):
        length = self.window_size if window_size is None else window_size
        for _ in range(config["co"]):
            length = length // 2  # MaxPool1d(2), stride=2
            if length < 1:
                return False
        return True

    def _is_valid_co(self, co):
        length = self.window_size
        for _ in range(int(co)):
            length //= 2
            if length < 1:
                return False
        return True

    def get_progress(self):
        if self.verbose:
            print(
                f"Progress: total_evals={self.eval_calls}, "
                f"new_trains={self.new_trains}, cache_hits={self.cache_hits}"
            )
