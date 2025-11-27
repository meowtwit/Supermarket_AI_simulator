import math, random, json, os, sys
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# =========================
# Game configuration
# =========================

RESOURCE_LIST = ["rice","egg","meat","curry","cheese","tomato","fish"]
RIDX = {k:i for i,k in enumerate(RESOURCE_LIST)}

DEFAULT_STOCK = {
    "rice":10,
    "egg":8,
    "meat":6,
    "curry":3,
    "cheese":4,
    "tomato":6,
    "fish":6,
}

RECIPES = {
    "omurice":       ({"rice":1,"egg":1},                    {4:2, 5:3, 6:3}),
    "curry":         ({"rice":1,"meat":1,"curry":1},         {4:7, 5:8, 6:9}),
    "cheese_burger": ({"meat":1,"cheese":1,"tomato":1},      {4:6, 5:7, 6:8}),
    "meuniere":      ({"egg":1,"fish":1},                    {4:3, 5:4, 6:4}),
    "cheese_omelet": ({"egg":1,"cheese":1,"tomato":1},       {4:6, 5:7, 6:8}),
    "special_curry": ({"rice":1,"meat":1,"cheese":1,"curry":1},{4:10,5:12,6:14}),
}

# =========================
# Data structures / utilities
# =========================

@dataclass
class TeamState:
    name: str
    is_learning: bool
    inventory: Dict[str,int] = field(default_factory=lambda:{k:0 for k in RESOURCE_LIST})
    picks: List[str] = field(default_factory=list)

def vec_from_dict(d: Dict[str,int]) -> List[float]:
    return [float(d.get(k,0)) for k in RESOURCE_LIST]

def softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(z-m) for z in logits]
    s = sum(exps)
    return [e/s for e in exps]

def sample_from_probs(p: List[float]) -> int:
    r = random.random()
    acc = 0.0
    for i,v in enumerate(p):
        acc += v
        if r <= acc:
            return i
    return len(p)-1

def upper_bounds_per_recipe(inv: Dict[str,int], req: Dict[str,int]) -> int:
    return min(inv.get(k,0)//c for k,c in req.items())

def score_inventory(inv: Dict[str,int], team_count: int):
    inv0 = {k:int(v) for k,v in inv.items()}
    rec_names = list(RECIPES.keys())
    reqs = [RECIPES[n][0] for n in rec_names]
    scores = [RECIPES[n][1][team_count] for n in rec_names]

    best_score = -10**9
    best_used = {n:0 for n in rec_names}
    best_left = inv0.copy()

    req_sum = [sum(r.values()) for r in reqs]
    density = [s/max(1,rs) for s,rs in zip(scores, req_sum)]
    order = sorted(range(len(rec_names)), key=lambda i:density[i], reverse=True)

    used = [0]*len(rec_names)

    def dfs(i:int, cur_score:int):
        nonlocal best_score, best_used, best_left, inv0, used
        if i == len(rec_names):
            leftovers = sum(inv0.values())
            total = cur_score - 2*leftovers
            if total > best_score:
                best_score = total
                best_used = {rec_names[j]:used[j] for j in range(len(rec_names))}
                best_left = inv0.copy()
            return
        ri = order[i]
        req = reqs[ri]
        s = scores[ri]
        ub = upper_bounds_per_recipe(inv0, req)
        for k in range(ub, -1, -1):
            if k>0:
                for _ in range(k):
                    for key,val in req.items():
                        inv0[key] -= val
            used[ri] += k
            dfs(i+1, cur_score + k*s)
            used[ri] -= k
            if k>0:
                for _ in range(k):
                    for key,val in req.items():
                        inv0[key] += val

    dfs(0,0)
    return best_score, best_used, best_left

# =========================
# Policies
# =========================

class BotPolicy:
    def act(self, obs: Dict) -> int:
        raise NotImplementedError

class RandomBot(BotPolicy):
    def act(self, obs: Dict) -> int:
        return random.randrange(len(RESOURCE_LIST))

class GreedyRecipeBot(BotPolicy):
    def act(self, obs: Dict) -> int:
        stock = obs["stock"]
        candidates = [i for i,k in enumerate(RESOURCE_LIST) if stock[k]>0] or list(range(len(RESOURCE_LIST)))
        base_score,_,_ = score_inventory(obs["me"].copy(), obs["team_count"])
        best_i, best_v = None, -1e9
        for i in candidates:
            inv = obs["me"].copy()
            inv[RESOURCE_LIST[i]] += 1
            s1,_,_ = score_inventory(inv, obs["team_count"])
            v = s1 - base_score
            if v > best_v:
                best_v, best_i = v, i
        return best_i

def feature_dim() -> int:
    return 7+7+7+7+6+1

def features(obs: Dict, a:int) -> List[float]:
    stock = vec_from_dict(obs["stock"])
    me = vec_from_dict(obs["me"])
    others = vec_from_dict(obs["others"])
    norm = [10,8,6,3,4,6,6]
    stock = [s/max(1,n) for s,n in zip(stock,norm)]
    me = [m/max(1,n) for m,n in zip(me,norm)]
    others = [o/max(1,n) for o,n in zip(others,norm)]
    onehot_a = [1.0 if i==a else 0.0 for i in range(len(RESOURCE_LIST))]
    res_name = RESOURCE_LIST[a]
    inc = []
    for _,(req,_) in RECIPES.items():
        inc.append(1.0 if res_name in req else 0.0)
    bias = [1.0]
    return stock + me + others + onehot_a + inc + bias

class LinearSoftmaxPolicy(BotPolicy):
    def __init__(self, weights: List[float]):
        self.A = len(RESOURCE_LIST)
        self.D = feature_dim()
        if len(weights) != self.A*self.D:
            raise ValueError("weight size mismatch")
        self.w = list(weights)

    def set_weights(self, w: List[float]):
        if len(w) != self.A*self.D:
            raise ValueError("weight size mismatch")
        self.w = list(w)

    def act(self, obs: Dict) -> int:
        logits = []
        for a in range(self.A):
            phi = features(obs, a)
            start = a*self.D
            z = 0.0
            for j,v in enumerate(phi):
                z += self.w[start+j]*v
            logits.append(z)
        probs = softmax(logits)
        return sample_from_probs(probs)

# =========================
# Async training environment (event-based)
# =========================

class AsyncTrainingEnv:
    """
    非同期版シミュレータ。
    各チームは「戻ってきた瞬間に次に出発できる」。
    1回のサイクル時間は N(30,5) 秒程度 + レジ待ち時間。
    レジは3台で、それぞれサービス時間が 5〜10秒。
    内部時間のみ扱い、描画はしない。
    """
    def __init__(self, team_names: List[str], learning_flags: List[bool],
                 init_stock: Dict[str,int]=None,
                 team_count_for_scores:int=None,
                 seed:int=0):
        assert len(team_names)==len(learning_flags)
        self.rng = random.Random(seed)
        self.stock = (init_stock or DEFAULT_STOCK).copy()
        self.teams = [TeamState(n, lf) for n,lf in zip(team_names, learning_flags)]
        self.team_count = team_count_for_scores or len(team_names)
        self.time = 0.0
        self.next_free = [0.0 for _ in team_names]  # when each team can leave next
        self.reg_free = [0.0,0.0,0.0]  # when each register becomes free
        self.history : List[Dict] = []

    def _trunc_normal(self, mu:float, sigma:float, low:float, high:float) -> float:
        while True:
            x = self.rng.gauss(mu, sigma)
            if low <= x <= high:
                return x

    def _obs_for_team(self, idx:int) -> Dict:
        my = self.teams[idx].inventory
        others = {k:0 for k in RESOURCE_LIST}
        for j,t in enumerate(self.teams):
            if j==idx: continue
            for k in RESOURCE_LIST:
                others[k]+=t.inventory[k]
        return {
            "stock": self.stock.copy(),
            "me": my.copy(),
            "others": others,
            "team_count": self.team_count,
        }

    def run_episode(self, policies: List[BotPolicy]) -> Dict:
        assert len(policies)==len(self.teams)
        # simulate until stock empty
        while sum(self.stock.values())>0:
            # pick team that becomes free next
            i = min(range(len(self.teams)), key=lambda k:self.next_free[k])
            depart_time = self.next_free[i]
            self.time = depart_time

            obs = self._obs_for_team(i)
            action = policies[i].act(obs)
            res_name = RESOURCE_LIST[action]

            took = False
            if self.stock[res_name] > 0:
                self.stock[res_name] -= 1
                self.teams[i].inventory[res_name] += 1
                self.teams[i].picks.append(res_name)
                took = True

            # nominal cycle length (without queue)
            cycle_nom = self._trunc_normal(30.0, 5.0, 10.0, 60.0)
            service_time = self.rng.uniform(5.0, 10.0)
            travel_noqueue = max(5.0, cycle_nom - service_time)

            # arrive at register halfway through travel
            t_arrive_reg = depart_time + travel_noqueue*0.5
            # choose register with earliest free time
            j = min(range(3), key=lambda r:self.reg_free[r])
            start_service = max(t_arrive_reg, self.reg_free[j])
            end_service = start_service + service_time
            self.reg_free[j] = end_service
            # travel back after register
            t_done = end_service + travel_noqueue*0.5
            self.next_free[i] = t_done

            self.history.append({
                "team_index": i,
                "team_name": self.teams[i].name,
                "resource": res_name,
                "took": took,
                "time_depart": depart_time,
                "time_arrive_register": t_arrive_reg,
                "time_start_service": start_service,
                "time_end_service": end_service,
                "time_done": t_done,
                "stock_after": self.stock.copy(),
            })

        # scoring
        results = []
        for t in self.teams:
            s, used, left = score_inventory(t.inventory.copy(), self.team_count)
            results.append({
                "team": t.name,
                "score": s,
                "used": used,
                "leftovers": left,
                "picks": t.picks.copy(),
            })
        leaderboard = sorted(results, key=lambda x:x["score"], reverse=True)
        return {
            "leaderboard": leaderboard,
            "raw": results,
            "history": self.history,
            "total_time": self.time,
        }

# =========================
# CEM trainer
# =========================

@dataclass
class CEMConfig:
    population:int = 40
    elite_frac:float = 0.2
    noise_std:float = 0.8
    iters:int = 20
    episodes_per_candidate:int = 3
    seed:int = 123

class CEMTrainer:
    def __init__(self, cfg:CEMConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.A = len(RESOURCE_LIST)
        self.D = feature_dim()
        self.dim = self.A*self.D
        self.mu = [0.0]*self.dim
        self.sigma = [cfg.noise_std]*self.dim

    def _sample_w(self)->List[float]:
        return [self.rng.gauss(m,s) for m,s in zip(self.mu, self.sigma)]

    def _evaluate_candidate(self, w:List[float],
                            team_count:int=5,
                            bot_counts:Tuple[int,int]=(2,1)) -> float:
        num_rand, num_greedy = bot_counts
        team_names : List[str] = []
        lflags : List[bool] = []
        policies : List[BotPolicy] = []
        for i in range(num_rand):
            team_names.append(f"BOT_R{i+1}")
            lflags.append(False)
            policies.append(RandomBot())
        for i in range(num_greedy):
            team_names.append(f"BOT_G{i+1}")
            lflags.append(False)
            policies.append(GreedyRecipeBot())
        team_names.append("LEARNER")
        lflags.append(True)
        policies.append(LinearSoftmaxPolicy(w))

        env = AsyncTrainingEnv(team_names, lflags, init_stock=DEFAULT_STOCK,
                               team_count_for_scores=team_count,
                               seed=self.rng.randint(0,10**9))
        result = env.run_episode(policies)
        for r in result["raw"]:
            if r["team"]=="LEARNER":
                return r["score"]
        return -9999.0

    def train(self, team_count:int=5, bot_counts:Tuple[int,int]=(2,1)) -> Dict:
        history = []
        for it in range(self.cfg.iters):
            pop = []
            for k in range(self.cfg.population):
                w = self._sample_w()
                scores = []
                for e in range(self.cfg.episodes_per_candidate):
                    s = self._evaluate_candidate(w, team_count, bot_counts)
                    scores.append(s)
                avg_s = sum(scores)/len(scores)
                pop.append((w, avg_s))
            pop.sort(key=lambda x:x[1], reverse=True)
            elite_n = max(1, int(self.cfg.elite_frac*self.cfg.population))
            elites = pop[:elite_n]
            for i in range(self.dim):
                vals = [e[0][i] for e in elites]
                m = sum(vals)/len(vals)
                v = sum((x-m)**2 for x in vals)/len(vals) + 1e-6
                self.mu[i] = m
                self.sigma[i] = math.sqrt(v)
            best = pop[0][1]
            avg = sum(s for _,s in pop)/len(pop)
            print(f"[CEM] iter {it+1}/{self.cfg.iters} best={best:.1f} avg={avg:.1f}")
            history.append({"iter":it,"best":best,"avg":avg})
        return {"mu":self.mu, "sigma":self.sigma, "history":history}

# =========================
# Save / load
# =========================

def save_weights(path:str, w:List[float]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path,"w") as f:
        json.dump({"weights":w}, f)

def load_weights(path:str)->List[float]:
    with open(path) as f:
        return json.load(f)["weights"]

# helper for text+visual obs
def make_obs_for_team(stock:Dict[str,int], teams:List[TeamState], idx:int, team_count:int)->Dict:
    my = teams[idx].inventory
    others = {k:0 for k in RESOURCE_LIST}
    for j,t in enumerate(teams):
        if j==idx: continue
        for k in RESOURCE_LIST:
            others[k]+=t.inventory[k]
    return {
        "stock": stock.copy(),
        "me": my.copy(),
        "others": others,
        "team_count": team_count,
    }

def make_teams_with_learner(w:List[float],
                            num_rand:int=2,
                            num_greedy:int=1) -> Tuple[List[str], List[bool], List[BotPolicy]]:
    team_names : List[str] = []
    lflags : List[bool] = []
    policies : List[BotPolicy] = []
    for i in range(num_rand):
        team_names.append(f"BOT_R{i+1}")
        lflags.append(False)
        policies.append(RandomBot())
    for i in range(num_greedy):
        team_names.append(f"BOT_G{i+1}")
        lflags.append(False)
        policies.append(GreedyRecipeBot())
    team_names.append("LEARNER")
    lflags.append(True)
    policies.append(LinearSoftmaxPolicy(w))
    return team_names, lflags, policies

# =========================
# Text mode demos
# =========================

def demo_train():
    cfg = CEMConfig()
    trainer = CEMTrainer(cfg)
    out = trainer.train(team_count=5, bot_counts=(2,1))
    w = out["mu"]
    path = os.path.join("artifacts","weights.json")
    save_weights(path, w)
    print("saved weights to", path)

def demo_play():
    path = os.path.join("artifacts","weights.json")
    if os.path.exists(path):
        w = load_weights(path)
        print("loaded weights from", path)
    else:
        print("no weights found, using zero weights")
        A, D = len(RESOURCE_LIST), feature_dim()
        w = [0.0]*(A*D)
    team_names, lflags, policies = make_teams_with_learner(w, num_rand=2, num_greedy=1)
    env = AsyncTrainingEnv(team_names, lflags, init_stock=DEFAULT_STOCK, team_count_for_scores=len(team_names), seed=2025)
    result = env.run_episode(policies)
    print("=== leaderboard ===")
    for r in result["leaderboard"]:
        print(f"{r['team']:>10s}: score={r['score']:3d}, leftovers={r['leftovers']}")
    print(f"total internal time ~ {result['total_time']:.1f} sec")

# =========================
# Pygame visual simulation (constant speed)
# =========================

def visual_demo():
    try:
        import pygame
    except ImportError:
        print("pygame is not installed. run: pip install pygame")
        return

    path = os.path.join("artifacts","weights.json")
    if os.path.exists(path):
        w = load_weights(path)
        print("loaded weights from", path)
    else:
        print("no weights found, using zero weights")
        A,D = len(RESOURCE_LIST), feature_dim()
        w = [0.0]*(A*D)

    team_names, lflags, policies = make_teams_with_learner(w, num_rand=2, num_greedy=1)
    teams = [TeamState(name=n, is_learning=lf) for n,lf in zip(team_names, lflags)]
    stock = DEFAULT_STOCK.copy()
    team_count = len(team_names)

    # geometry
    WIDTH, HEIGHT = 900, 600
    BG = (245,245,245)
    TEAM_COLORS = [
        (220,20,60),
        (30,144,255),
        (50,205,50),
        (255,140,0),
        (138,43,226),
        (0,0,0),
    ]

    WAIT_Y = HEIGHT - 80
    WAIT_X0 = 80
    WAIT_STEP = 70

    AISLE_X = 450
    SHELF_Y_TOP = 180
    SHELF_Y_BOTTOM = HEIGHT - 140
    dy = (SHELF_Y_BOTTOM - SHELF_Y_TOP) / max(1,len(RESOURCE_LIST)-1)

    resource_pos : Dict[str,Tuple[float,float]] = {}
    for i,res in enumerate(RESOURCE_LIST):
        resource_pos[res] = (AISLE_X, SHELF_Y_TOP + i*dy)

    team_wait_pos : List[Tuple[float,float]] = []
    for i in range(team_count):
        team_wait_pos.append((WAIT_X0 + i*WAIT_STEP, WAIT_Y))

    REGISTER_Y = 110
    REG_X0 = 580
    REG_STEP = 80
    register_pos = [(REG_X0 + i*REG_STEP, REGISTER_Y) for i in range(3)]

    # speed and timing (user can change)
    RUN_SPEED = 180.0  # px per second (一定速度)
    SERVICE_TIME_MIN = 1.0  # seconds (real time)
    SERVICE_TIME_MAX = 2.0

    pygame.init()
    screen = pygame.display.set_mode((WIDTH,HEIGHT))
    pygame.display.set_caption("Cooking Game Visual Simulation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None,20)
    bigfont = pygame.font.SysFont(None,32)

    class Runner:
        def __init__(self, idx:int):
            self.idx = idx
            self.color = TEAM_COLORS[idx % len(TEAM_COLORS)]
            self.pos = list(team_wait_pos[idx])
            self.state = "idle"  # idle, to_shelf, to_register, queue_wait, serving, returning, stopped
            self.target_pos = self.pos[:]
            self.target_resource = None
            self.lane = None
            self.service_remaining = 0.0
            self.picked = False

        def set_target(self, pos:Tuple[float,float], new_state:str):
            self.target_pos = [pos[0], pos[1]]
            self.state = new_state

        def move_towards(self, dt:float):
            if self.state not in ("to_shelf","to_register","returning"):
                return
            x,y = self.pos
            tx,ty = self.target_pos
            dx,dy = tx-x, ty-y
            dist = math.hypot(dx,dy)
            if dist < 1e-6:
                self.pos = [tx,ty]
                return
            max_move = RUN_SPEED * dt
            if max_move >= dist:
                self.pos = [tx,ty]
            else:
                self.pos = [x + dx/dist*max_move, y + dy/dist*max_move]

        def at_target(self) -> bool:
            return math.hypot(self.pos[0]-self.target_pos[0],
                              self.pos[1]-self.target_pos[1]) < 1.0

        def draw(self, surf):
            import pygame  # local
            pygame.draw.circle(surf, self.color, (int(self.pos[0]), int(self.pos[1])), 11)
            if self.picked:
                pygame.draw.circle(surf, (0,0,0), (int(self.pos[0]), int(self.pos[1])), 13, 2)

    runners = [Runner(i) for i in range(team_count)]

    # register queues
    lane_queues : List[List[int]] = [[],[],[]]   # team indices waiting
    lane_serving : List[int] = [None,None,None]  # current team idx or None
    lane_service_remaining : List[float] = [0.0,0.0,0.0]

    def all_stock_empty()->bool:
        return sum(stock.values())==0

    def any_active_runner()->bool:
        for r in runners:
            if r.state in ("to_shelf","to_register","queue_wait","serving","returning"):
                return True
        for q in lane_queues:
            if q:
                return True
        for s in lane_serving:
            if s is not None:
                return True
        return False

    def decide_for_team(i:int):
        # only called when runner i is idle and there is stock left
        if all_stock_empty():
            runners[i].state = "stopped"
            return
        obs = make_obs_for_team(stock, teams, i, team_count)
        act = policies[i].act(obs)
        res = RESOURCE_LIST[act]
        runners[i].target_resource = res
        runners[i].picked = False
        runners[i].set_target(resource_pos[res], "to_shelf")

    # main loop
    running = True
    show_result = False
    result_cache = None

    while running:
        dt_ms = clock.tick(60)
        dt = dt_ms/1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        if not show_result:
            # move runners
            for r in runners:
                r.move_towards(dt)

            # handle arrivals / state transitions
            for i,r in enumerate(runners):
                # idle -> decide
                if r.state=="idle" and not all_stock_empty():
                    decide_for_team(i)

                # reached shelf
                if r.state=="to_shelf" and r.at_target():
                    res = r.target_resource
                    if res is not None and stock[res] > 0:
                        stock[res] -= 1
                        teams[i].inventory[res] += 1
                        teams[i].picks.append(res)
                        r.picked = True
                    else:
                        r.picked = False
                    # choose lane: shortest queue length
                    lane = min(range(3), key=lambda j: len(lane_queues[j]) + (1 if lane_serving[j] is not None else 0))
                    r.lane = lane
                    r.set_target(register_pos[lane], "to_register")

                # reached register entry
                if r.state=="to_register" and r.at_target():
                    lane = r.lane
                    if lane is None:
                        lane = 0
                        r.lane = 0
                    # join queue or go directly to service
                    if lane_serving[lane] is None and not lane_queues[lane]:
                        lane_serving[lane] = i
                        lane_service_remaining[lane] = random.uniform(SERVICE_TIME_MIN, SERVICE_TIME_MAX)
                        r.state = "serving"
                        r.pos = list(register_pos[lane])
                    else:
                        lane_queues[lane].append(i)
                        r.state = "queue_wait"

                # returning reached home
                if r.state=="returning" and r.at_target():
                    r.state = "idle"
                    r.picked = False
                    r.target_resource = None
                    r.lane = None

            # update registers (service + queue)
            for lane in range(3):
                # update serving
                idx = lane_serving[lane]
                if idx is not None:
                    lane_service_remaining[lane] -= dt
                    if lane_service_remaining[lane] <= 0.0:
                        # finish
                        r = runners[idx]
                        r.set_target(team_wait_pos[idx], "returning")
                        lane_serving[lane] = None
                # pull next from queue
                if lane_serving[lane] is None and lane_queues[lane]:
                    idx = lane_queues[lane].pop(0)
                    lane_serving[lane] = idx
                    lane_service_remaining[lane] = random.uniform(SERVICE_TIME_MIN, SERVICE_TIME_MAX)
                    r = runners[idx]
                    r.state = "serving"
                    r.pos = list(register_pos[lane])

                # update positions of queued runners (just stack them visually)
                for qi, tid in enumerate(lane_queues[lane]):
                    r = runners[tid]
                    offset = 25*(qi+1)
                    r.pos = [register_pos[lane][0], register_pos[lane][1] + offset]

            # decide if simulation finished
            if all_stock_empty() and not any_active_runner():
                # compute result once
                if result_cache is None:
                    results = []
                    for tstate in teams:
                        s,used,left = score_inventory(tstate.inventory.copy(), team_count)
                        results.append({"team":tstate.name,"score":s,"used":used,"leftovers":left})
                    leaderboard = sorted(results, key=lambda x:x["score"], reverse=True)
                    result_cache = leaderboard
                show_result = True

        # drawing
        screen.fill(BG)

        # waiting area
        pygame.draw.rect(screen,(230,230,230),(40,WAIT_Y-40,WIDTH-80,80))
        t = font.render("Waiting area", True, (0,0,0))
        screen.blit(t,(50, WAIT_Y-58))

        # aisle
        pygame.draw.rect(screen,(235,235,255),(AISLE_X-30,SHELF_Y_TOP-40,60,SHELF_Y_BOTTOM-SHELF_Y_TOP+80))
        t = font.render("Ingredients", True, (0,0,80))
        screen.blit(t,(AISLE_X-40,SHELF_Y_TOP-58))

        for res,(x,y) in resource_pos.items():
            pygame.draw.circle(screen,(255,255,255),(int(x),int(y)),16)
            pygame.draw.circle(screen,(150,150,150),(int(x),int(y)),16,2)
            t = font.render(res[0].upper(), True, (0,0,0))
            screen.blit(t,(int(x)-5,int(y)-7))

        # registers
        for j,(x,y) in enumerate(register_pos):
            pygame.draw.rect(screen,(255,240,200),(x-25,y-20,50,40))
            pygame.draw.rect(screen,(200,150,80),(x-25,y-20,50,40),2)
            t = font.render(f"REG{j+1}", True, (80,40,0))
            screen.blit(t,(x-22,y-7))

        # team markers at waiting positions
        for i,(x,y) in enumerate(team_wait_pos):
            pygame.draw.circle(screen, TEAM_COLORS[i%len(TEAM_COLORS)], (int(x),int(y)), 8)
            t = font.render(team_names[i], True, (0,0,0))
            screen.blit(t,(x-25,y+15))

        # runners
        for r in runners:
            r.draw(screen)

        # stock display
        sx, sy = WIDTH-220, 15
        t = font.render("Stock", True, (0,0,0))
        screen.blit(t,(sx,sy))
        sy += 18
        for res in RESOURCE_LIST:
            v = stock.get(res,0)
            t = font.render(f"{res}: {v}", True, (0,0,0))
            screen.blit(t,(sx,sy))
            sy += 16

        if show_result and result_cache is not None:
            box = pygame.Rect(WIDTH//2-200, HEIGHT//2-140, 400, 260)
            pygame.draw.rect(screen,(255,255,255),box)
            pygame.draw.rect(screen,(0,0,0),box,2)
            t = bigfont.render("Final scores", True, (0,0,0))
            screen.blit(t,(box.x+120, box.y+10))
            sy = box.y+60
            for r in result_cache:
                line = f"{r['team']}: {r['score']} pts"
                t = font.render(line, True, (0,0,0))
                screen.blit(t,(box.x+60, sy))
                sy += 22
            t = font.render("Close window to quit.", True, (80,80,80))
            screen.blit(t,(box.x+100, box.y+box.height-35))

        pygame.display.flip()

    pygame.quit()

# =========================
# main
# =========================

USAGE = """Usage:
  python cooking_game_ai.py train    # headless async training (CEM)
  python cooking_game_ai.py play     # headless one match summary
  python cooking_game_ai.py visual   # pygame visual simulation with constant speed
"""

if __name__ == "__main__":
    if len(sys.argv)<2:
        print(USAGE)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd=="train":
        demo_train()
    elif cmd=="play":
        demo_play()
    elif cmd=="visual":
        visual_demo()
    else:
        print(USAGE)
