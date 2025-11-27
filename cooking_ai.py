# coding: utf-8
"""
Cooking Battle AI - Self-Play & League (cookai-opponent pool + multi-learner)
- Train modes: CEM / GA / REINFORCE (rl) / Q-learning (q) / NN Unsupervised + CEM Head (nn_unsup)
- Opponent pool: --opp auto (load *.cookai in current dir) or --opp_files ...
- Per-episode opponent sampling: --opp_k K
- Multi-learner: --nl N to place multiple learning AIs in one episode (with/without bots)
- Bots toggle: default ON, disable by --no_bots
- League: round-robin-ish evaluation among *.cookai (and optional bots)

Also retains:
- play -all N
- play -times M
- visual with JP font discovery

Usage quick ref:
  Train vs local cookai with CEM, 2 learners + bots:
    python cooking_game_ai.py train --mode cem --iters 25 --population 60 --nr 1 --ng 1 --nl 2 --opp auto --opp_k 3

  GA train vs only cookai pool (no bots), 5 learners:
    python cooking_game_ai.py train --mode ga --iters 30 --population 80 --nr 0 --ng 0 --nl 5 --opp auto --opp_k 4 --no_bots

  League evaluation:
    python cooking_game_ai.py league --rounds 200
"""

import os, sys, json, math, random, time, argparse, csv
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from glob import glob

# =========================
# Game configuration
# =========================

RESOURCE_LIST = ["rice","egg","meat","curry","cheese","tomato","fish"]
RIDX = {k:i for i,k in enumerate(RESOURCE_LIST)}
DEFAULT_STOCK = {"rice":10,"egg":12,"meat":8,"curry":4,"cheese":8,"tomato":6,"fish":8}

RECIPES = {
    "omurice":       ({"rice":1,"egg":1},                    {4:2, 5:3, 6:3}),
    "curry":         ({"rice":1,"meat":1,"curry":1},         {4:7, 5:8, 6:9}),
    "cheese_burger": ({"meat":1,"cheese":1,"tomato":1},      {4:6, 5:7, 6:8}),
    "meuniere":      ({"egg":1,"fish":1},                    {4:3, 5:4, 6:4}),
    "cheese_omelet": ({"egg":1,"cheese":1,"tomato":1},       {4:6, 5:7, 6:8}),
    "special_curry": ({"rice":1,"meat":1,"cheese":1,"curry":1},{4:10,5:12,6:14}),
}
RECIPE_JP = {
    "omurice": "オムライス", "curry":"カレーライス", "cheese_burger":"チーズハンバーグ",
    "meuniere":"ムニエル", "cheese_omelet":"チーズオムレツ", "special_curry":"スペシャルカレー"
}
ING_JP = {"rice":"米","egg":"卵","meat":"肉","curry":"カレー粉","cheese":"チーズ","tomato":"トマト","fish":"魚"}

ACTION_LIST = RESOURCE_LIST + ["skip"]
A_SKIP = len(RESOURCE_LIST)
ACTIONS = list(range(len(ACTION_LIST)))

# default train layout (overridden by CLI)
TRAIN_NUM_RANDOM   = 2
TRAIN_NUM_GREEDY   = 1
TRAIN_NUM_LEARNERS = 1

# =========================
# Utilities
# =========================

def softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(z-m) for z in logits]
    s = sum(exps)
    return [e/s for e in exps]

def dot(a: List[float], b: List[float]) -> float:
    return sum(x*y for x,y in zip(a,b))

def vec_from_dict(d: Dict[str,int]) -> List[float]:
    return [float(d.get(k,0)) for k in RESOURCE_LIST]

def norm_stock(v: List[float]) -> List[float]:
    norm = [10,8,6,3,4,6,6]
    return [vi/max(1,ni) for vi,ni in zip(v,norm)]

def onehot(idx: int, n: int) -> List[float]:
    return [1.0 if i==idx else 0.0 for i in range(n)]

def format_score_expression(used:Dict[str,int], leftovers:Dict[str,int], score:int, team_count:int)->str:
    terms=[]
    for rname,cnt in used.items():
        if cnt<=0: continue
        per = RECIPES[rname][1][team_count]
        terms.append(f"{RECIPE_JP.get(rname,rname)}{per*cnt}点")
    expr = "+".join(terms) if terms else "料理による得点0点"
    leftover_total = sum(leftovers.values())
    if leftover_total>0:
        penalty = 2*leftover_total
        names=[]
        for ing,c in leftovers.items():
            if c<=0: continue
            jp=ING_JP.get(ing,ing)
            names.append(f"{jp}×{c}" if c>1 else jp)
        expr += f"-ペナルティ{penalty}点(" + "、".join(names) + ")"
    expr += f" = {score}点"
    return expr

def clone_obs_for_log(obs: Dict) -> Dict:
    return {"stock": {k:int(v) for k,v in obs["stock"].items()},
            "me":    {k:int(v) for k,v in obs["me"].items()},
            "team_count": int(obs["team_count"])}


LOG_PATH = "event_log.csv"

def log_pick_event(player: str, res: str, stock: Dict[str,int]):
    """
    プレイヤーが食材を1つ取得した瞬間を CSV に1行追記する。
    フォーマット:
      timestamp, player, resource, event_text, left_rice, left_egg, ..., left_fish
    """
    try:
        header_needed = not os.path.exists(LOG_PATH)
        with open(LOG_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            if header_needed:
                writer.writerow(
                    ["timestamp", "player", "resource", "event_text"]
                    + [f"left_{k}" for k in RESOURCE_LIST]
                )

            event_text = f"{player} got {res}; left food: " + ", ".join(
                f"{k}={stock.get(k,0)}" for k in RESOURCE_LIST
            )
            row = [time.time(), player, res, event_text] \
                  + [stock.get(k,0) for k in RESOURCE_LIST]
            writer.writerow(row)
    except Exception:
        # ログの失敗で学習が止まらないように、ここでは握りつぶす
        pass

# =========================
# Scoring (exact small DFS)
# =========================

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
    used=[0]*len(rec_names)

    def dfs(i: int, cur: int):
        nonlocal best_score,best_used,best_left,inv0,used
        if i==len(rec_names):
            leftovers = sum(inv0.values())
            total = cur - 2*leftovers
            if total>best_score:
                best_score=total
                best_used={rec_names[j]:used[j] for j in range(len(rec_names))}
                best_left=inv0.copy()
            return
        ri=order[i]; req=reqs[ri]; s=scores[ri]
        ub=upper_bounds_per_recipe(inv0,req)
        for k in range(ub,-1,-1):
            if k>0:
                for _ in range(k):
                    for key,val in req.items(): inv0[key]-=val
            used[ri]+=k
            dfs(i+1, cur + k*s)
            used[ri]-=k
            if k>0:
                for _ in range(k):
                    for key,val in req.items(): inv0[key]+=val
    dfs(0,0)
    return best_score, best_used, best_left

# =========================
# Features & Policies
# =========================

def feature_dim()->int:
    return 7+7+8+6+1

def features(obs: Dict, action: int) -> List[float]:
    stock = norm_stock(vec_from_dict(obs["stock"]))
    me    = norm_stock(vec_from_dict(obs["me"]))
    aoh   = onehot(action, len(ACTION_LIST))
    inc   = []
    if action < len(RESOURCE_LIST):
        res = RESOURCE_LIST[action]
        for _,(req,_) in RECIPES.items(): inc.append(1.0 if res in req else 0.0)
    else:
        inc = [0.0]*len(RECIPES)
    return stock + me + aoh + inc + [1.0]

class Policy:
    def act(self, obs: Dict, mask_zero_stock: bool=True) -> int:
        raise NotImplementedError

class RandomBot(Policy):
    def act(self, obs: Dict, mask_zero_stock=True)->int:
        valid = [i for i,res in enumerate(RESOURCE_LIST) if obs["stock"].get(res,0)>0] or list(range(len(RESOURCE_LIST)))
        return random.choice(valid)

class GreedyBot(Policy):
    def act(self, obs: Dict, mask_zero_stock=True)->int:
        stock = obs["stock"]
        candidates = [i for i,res in enumerate(RESOURCE_LIST) if stock.get(res,0)>0]
        if not candidates: return 0
        base,_,_ = score_inventory(obs["me"].copy(), obs["team_count"])
        best_i, best_v = candidates[0], -1e9
        for i in candidates:
            inv = obs["me"].copy()
            inv[RESOURCE_LIST[i]] += 1
            s1,_,_ = score_inventory(inv, obs["team_count"])
            v = s1 - base
            if v>best_v: best_v, best_i = v, i
        return best_i

class LinearSoftmaxPolicy(Policy):
    def __init__(self, w: List[float]):
        self.A = len(ACTION_LIST); self.D = feature_dim()
        if len(w)!=self.A*self.D: raise ValueError("weight size mismatch")
        self.w = list(w)
    def weights(self)->List[float]: return list(self.w)
    def set_weights(self,w:List[float]):
        if len(w)!=self.A*self.D: raise ValueError("weight size mismatch")
        self.w=list(w)
    def act(self, obs: Dict, mask_zero_stock=True)->int:
        logits=[]
        for a in ACTIONS:
            if mask_zero_stock and a< len(RESOURCE_LIST) and obs["stock"].get(RESOURCE_LIST[a],0)<=0:
                logits.append(-1e9); continue
            phi = features(obs,a); start=a*self.D
            z=0.0
            for j,v in enumerate(phi): z += self.w[start+j]*v
            logits.append(z)
        p = softmax(logits)
        r=random.random(); s=0.0
        for i,pi in enumerate(p):
            s+=pi
            if r<=s: return i
        return len(p)-1

class LinearQPolicy(Policy):
    def __init__(self, w: List[float]):
        self.A=len(ACTION_LIST); self.D=feature_dim()
        if len(w)!=self.A*self.D: raise ValueError("Q weight size mismatch")
        self.w=list(w); self.eps=0.1
    def weights(self)->List[float]: return list(self.w)
    def set_weights(self,w:List[float]): 
        if len(w)!=self.A*self.D: raise ValueError("Q weight size mismatch")
        self.w=list(w)
    def q_values(self, obs: Dict)->List[float]:
        qs=[]
        for a in ACTIONS:
            phi=features(obs,a); start=a*self.D
            z=0.0
            for j,v in enumerate(phi): z+=self.w[start+j]*v
            qs.append(z)
        return qs
    def act(self, obs: Dict, mask_zero_stock=True)->int:
        if random.random()<self.eps:
            valid = [i for i in ACTIONS if (i==A_SKIP or not mask_zero_stock or obs["stock"].get(RESOURCE_LIST[i],0)>0)]
            return random.choice(valid)
        qs=self.q_values(obs)
        if mask_zero_stock:
            for i in range(len(RESOURCE_LIST)):
                if obs["stock"].get(RESOURCE_LIST[i],0)<=0: qs[i]=-1e9
        best=max(qs); idxs=[i for i,q in enumerate(qs) if q==best]
        return random.choice(idxs)

# =========================
# Event-driven Environment
# =========================

@dataclass
class TeamState:
    name:str
    is_learning:bool
    inventory:Dict[str,int]=field(default_factory=lambda:{k:0 for k in RESOURCE_LIST})
    picks:List[str]=field(default_factory=list)
    active:bool=True

class EventEnv:
    def __init__(self, team_names: List[str], learning_flags: List[bool],
                 init_stock: Dict[str,int]=None, team_count_for_scores:int=None, seed:int=0):
        assert len(team_names)==len(learning_flags)
        self.rng=random.Random(seed)
        self.stock=(init_stock or DEFAULT_STOCK).copy()
        self.teams=[TeamState(n,lf) for n,lf in zip(team_names,learning_flags)]
        self.team_count = team_count_for_scores or len(self.teams)
        self.time=0.0
        self.reg_free=[0.0,0.0,0.0]
        self.target_res = [None]*len(self.teams)
        self.arrive_shelf_time=[0.0]*len(self.teams)
        self.arrive_register_time=[0.0]*len(self.teams)
        self.return_time=[0.0]*len(self.teams)
        self.learning_flags = learning_flags[:]  
        self.step_logs = [[] for _ in range(len(self.teams))]
        # True の間は食材取得イベントを CSV に書き出す
        self.log_events = True


    def _trunc_normal(self, mu:float, sigma:float, lo:float, hi:float)->float:
        while True:
            x=self.rng.gauss(mu,sigma)
            if lo<=x<=hi: return x

    def _obs_for(self, i:int)->Dict:
        me=self.teams[i].inventory
        return {"stock": self.stock.copy(), "me": me.copy(), "team_count": self.team_count}

    def done(self)->bool:
        return sum(self.stock.values())==0 or not any(t.active for t in self.teams)

    def run_episode(self, policies: List[Policy], episodes_log: bool=False)->Dict:
        n=len(self.teams)
        next_free=[0.0]*n
        while not self.done():
            actives=[i for i,t in enumerate(self.teams) if t.active]
            if not actives: break
            i=min(actives, key=lambda k: next_free[k])
            self.time = next_free[i]
            obs=self._obs_for(i)
            a=policies[i].act(obs, mask_zero_stock=True)
            if a==A_SKIP:
                self.teams[i].active=False
                next_free[i]=float('inf')
                continue
            res=RESOURCE_LIST[a]; self.target_res[i]=res
            cycle_nom = self._trunc_normal(30.0,5.0,10.0,60.0)
            service_time = self.rng.uniform(5.0,10.0)
            travel_half = max(2.0, (cycle_nom - service_time)/2.0)

            t_arrive_shelf = self.time + travel_half
            self.time = t_arrive_shelf
            if self.stock.get(res,0)>0:
                self.stock[res]-=1
                self.teams[i].inventory[res]+=1
                self.teams[i].picks.append(res)
                if self.log_events:
                    log_pick_event(self.teams[i].name, res, self.stock)
            else:
                reobs=self._obs_for(i)
                a2=policies[i].act(reobs, mask_zero_stock=True)
                if a2==A_SKIP:
                    next_free[i] = self.time + travel_half
                    continue
                res2=RESOURCE_LIST[a2]
                if self.stock.get(res2,0)>0:
                    self.stock[res2]-=1
                    self.teams[i].inventory[res2]+=1
                    self.teams[i].picks.append(res2)
                    if self.log_events:
                        log_pick_event(self.teams[i].name, res2, self.stock)
                else:
                    next_free[i]=self.time + travel_half
                    continue


            t_arrive_reg = self.time + travel_half*0.2
            j=min(range(3), key=lambda r:self.reg_free[r])
            t_start = max(t_arrive_reg, self.reg_free[j])
            t_end   = t_start + service_time
            self.reg_free[j]=t_end
            next_free[i] = t_end + travel_half*0.8

        results=[]
        for ti,t in enumerate(self.teams):
            s,used,left=score_inventory(t.inventory.copy(), self.team_count)
            results.append({"team":t.name,"score":s,"used":used,"leftovers":left,"picks":t.picks.copy()})
            if self.step_logs[ti] and self.learning_flags[ti]:
                s_terminal = results[-1]["score"]
                last_s = 0.0
                obs_last = clone_obs_for_log({"stock":{}, "me":t.inventory.copy(), "team_count":self.team_count})
                self.step_logs[ti].append( (obs_last, A_SKIP, float(s_terminal - last_s), obs_last) )

        leaderboard=sorted(results,key=lambda x:x["score"], reverse=True)
        # 追加: 順位ベクトル
        places = {r["team"]: (1+leaderboard.index(r)) for r in leaderboard}
        return {"leaderboard":leaderboard,"raw":results, "logs": self.step_logs, "places": places}

# =========================
# Opponent pool (.cookai)
# =========================

def save_cookai(ai: Dict, prefix: str)->str:
    existing=sorted(glob(f"{prefix}_*.cookai"))
    idx = 1
    if existing:
        last=existing[-1]
        try:
            idx=int(os.path.splitext(last)[0].split("_")[-1])+1
        except: idx=1
    fname=f"{prefix}_{idx:03d}.cookai"
    with open(fname,"w",encoding="utf-8") as f: json.dump(ai,f,ensure_ascii=False,indent=2)
    print("Saved", fname)
    return fname

def load_cookai(path: str)->Policy:
    with open(path,"r",encoding="utf-8") as f: ai=json.load(f)
    ai_type=ai.get("ai_type","CEM")
    if ai_type in ("CEM","GA","RL"):
        w=ai["weights"]; return LinearSoftmaxPolicy(w)
    if ai_type=="Q":
        w=ai["weights"]; p=LinearQPolicy(w); p.eps=0.0; return p
    if ai_type=="NN":
        enc=ai["encoder"]; head=ai["head"]; H=enc["hidden"]; W1=enc["W1"]; b1=enc["b1"]
        class NNHeadPolicy(Policy):
            def __init__(self): self.W1=W1; self.b1=b1; self.w=head["weights"]; self.H=H
            def _enc(self, x):
                h=[0.0]*self.H
                for i in range(self.H):
                    z=self.b1[i]
                    for j in range(len(x)): z+= self.W1[i][j]*x[j]
                    h[i]=math.tanh(z)
                return h
            def act(self, obs, mask_zero_stock=True):
                x = norm_stock(vec_from_dict(obs["stock"])) + norm_stock(vec_from_dict(obs["me"]))
                h=self._enc(x); logits=[]
                for a in ACTIONS:
                    start=a*self.H; z=0.0
                    for j in range(self.H): z+= self.w[start+j]*h[j]
                    if mask_zero_stock and a< len(RESOURCE_LIST) and obs["stock"].get(RESOURCE_LIST[a],0)<=0:
                        z=-1e9
                    logits.append(z)
                p=softmax(logits)
                r=random.random(); s=0.0
                for i,pi in enumerate(p):
                    s+=pi
                    if r<=s: return i
                return len(p)-1
        return NNHeadPolicy()
    raise ValueError(f"Unknown ai_type in {path}")

def load_cookai_pool(auto: bool, files: List[str])->List[Tuple[str,Policy]]:
    paths = []
    if auto:
        paths = sorted(glob("*.cookai"))
    else:
        for p in files: 
            if os.path.exists(p) and p.endswith(".cookai"): paths.append(p)
    pool=[]
    for p in paths:
        try:
            pol = load_cookai(p)
            name = os.path.splitext(os.path.basename(p))[0]
            pool.append((name, pol))
        except Exception as e:
            print("Failed to load", p, e)
    return pool

# =========================
# Team composition helpers (play/visual)
# =========================

def compose_teams_all(total:int, ai_files: Optional[List[str]]=None):
    if ai_files is None or len(ai_files)==0:
        ai_files=sorted(glob("*.cookai"))
    ai_policies=[]
    for p in ai_files:
        try:
            ai_policies.append((os.path.splitext(os.path.basename(p))[0], load_cookai(p)))
        except Exception as e:
            print("Failed to load", p, e)
    A=len(ai_policies)
    leftover=max(0, total-A)
    num_random = (leftover+1)//2
    num_greely = leftover - num_random
    names=[]; flags=[]; policies=[]
    for name,pol in ai_policies[:A]:
        names.append(name); flags.append(True); policies.append(pol)
    for i in range(num_random):
        names.append(f"random{i+1}"); flags.append(False); policies.append(RandomBot())
    for i in range(num_greely):
        names.append(f"greely{i+1}"); flags.append(False); policies.append(GreedyBot())
    while len(names)<total:
        i=len([n for n in names if n.startswith("random")])+1
        names.append(f"random{i}"); flags.append(False); policies.append(RandomBot())
    return names, flags, policies

# =========================
# Headless play & evaluation
# =========================

def play_all(total:int, ai_files: Optional[List[str]]=None):
    names,flags,policies = compose_teams_all(total, ai_files)
    env=EventEnv(names,flags,init_stock=DEFAULT_STOCK,team_count_for_scores=len(names),seed=2025)
    res=env.run_episode(policies)
    print("=== Leaderboard ===")
    for r in res["leaderboard"]:
        print(f"{r['team']}: {r['score']} pts")
    print("\nDetails:")
    for r in res["raw"]:
        expr = format_score_expression(r["used"], r["leftovers"], r["score"], len(names))
        print(f"- {r['team']:>12s}: {expr} / picks={len(r['picks'])}")

def play_times(total:int, times:int, ai_files: Optional[List[str]]=None):
    names,flags,policies = compose_teams_all(total, ai_files)
    stats = {names[i]:{"scores":[], "places":[] } for i in range(len(names))}
    for t in range(times):
        env=EventEnv(names,flags,init_stock=DEFAULT_STOCK,team_count_for_scores=len(names),seed=2025+t)
        res=env.run_episode(policies)
        for r in res["raw"]:
            stats[r["team"]]["scores"].append(r["score"])
            stats[r["team"]]["places"].append(res["places"][r["team"]])
    print(f"=== {times} runs ===")
    for nm,st in stats.items():
        scs=st["scores"]; pls=st["places"]
        avg = sum(scs)/len(scs)
        first = sum(1 for p in pls if p==1)/len(pls)*100.0
        second= sum(1 for p in pls if p==2)/len(pls)*100.0
        third = sum(1 for p in pls if p==3)/len(pls)*100.0
        print(f"{nm:>12s} : avg {avg:.2f} pts, 1st {first:.1f}%, 2nd {second:.1f}%, 3rd {third:.1f}%")

# =========================
# Visual (pygame)
# =========================

_font_cache = {}
def load_font(size: int):
    global _font_cache
    if size in _font_cache: return _font_cache[size]
    try:
        import pygame as _pg
    except ImportError:
        raise RuntimeError("pygame not installed. pip install pygame")
    _pg.font.init()
    local_candidates = [
        "jpfont.otf","jpfont.ttf","NotoSansJP-Regular.otf","NotoSansJP-Regular.ttf","NotoSans.ttf",
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/ヒラギノ明朝 ProN.ttc",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc"
    ]
    for c in local_candidates:
        if os.path.exists(c):
            try:
                font = _pg.font.Font(c, size)
                _font_cache[size] = font
                if size == 20: print(f"[Font] Using {c}")
                return font
            except Exception as e:
                print(f"[Font Error] {e}")
    print("[Font] Japanese font not found — fallback may show tofu □")
    font = _pg.font.SysFont("Arial Unicode MS", size)
    _font_cache[size] = font
    return font

def visual_all(total:int, ai_files: Optional[List[str]]=None, log_csv: Optional[str]=None):
    try:
        import pygame
    except ImportError:
        print("pygame not installed. pip install pygame"); return
    pygame.font.init()
    FONT_PATH=None
    for c in ["jpfont.ttf","jp_font.ttf","NotoSansJP-Regular.otf","NotoSansJP-Regular.ttf","NotoSans.ttf"]:
        if os.path.exists(c): FONT_PATH=c; break
    if FONT_PATH: print(f"[Font] Using Japanese font: {FONT_PATH}")
    else: print("[Font] jpfont.ttf not found — fallback")

    names,flags,policies = compose_teams_all(total, ai_files)
    WIDTH, HEIGHT = 1600, 960  # bigger
    BG = (245,245,245)
    TEAM_COLORS=[(220,20,60),(30,144,255),(50,205,50),(255,140,0),(138,43,226),(0,0,0),(70,70,70),(100,149,237)]
    WAIT_Y=HEIGHT-150; WAIT_X0=80; WAIT_STEP=130
    AISLE_X=700; SHELF_Y_TOP=170; SHELF_Y_BOTTOM=HEIGHT-220
    COLS=4
    REGISTER_Y=130; REG_X0=1050; REG_STEP=90
    RUN_SPEED=230.0
    SERVICE_TIME_MIN=1.0; SERVICE_TIME_MAX=2.0
    dy = (SHELF_Y_BOTTOM - SHELF_Y_TOP) / max(1,len(RESOURCE_LIST)-1)

    res_center={res:(AISLE_X, SHELF_Y_TOP + i*dy) for i,res in enumerate(RESOURCE_LIST)}
    shelf_units={}
    for res in RESOURCE_LIST:
        cx,cy = res_center[res]; n=DEFAULT_STOCK[res]
        units=[]; rows = math.ceil(n/COLS)
        spacing_y=22; spacing_x=22
        start_y = cy - (rows-1)*spacing_y/2
        start_x = cx - (COLS-1)*spacing_x/2
        for idx in range(n):
            r=idx//COLS; c=idx%COLS
            units.append({"x":start_x + c*spacing_x, "y":start_y + r*spacing_y, "alive":True})
        shelf_units[res]=units

    team_wait_pos=[(WAIT_X0 + i*WAIT_STEP, WAIT_Y) for i in range(len(names))]
    register_pos=[(REG_X0 + i*REG_STEP, REGISTER_Y) for i in range(3)]

    stock=DEFAULT_STOCK.copy()
    teams=[TeamState(n, f) for n,f in zip(names,flags)]
    team_count=len(teams)

    # ▼▼▼ ここから CSV ログ初期化 ▼▼▼
    csv_file = None
    csv_writer = None
    event_step = 0
    sim_time = 0.0  # シミュレーション時間（フレームごとに dt 加算）

    if log_csv is not None:
        csv_file = open(log_csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        header = ["step", "sim_time", "player", "is_learning", "picked", "left_food"]
        header += [f"stock_{k}" for k in RESOURCE_LIST]
        csv_writer.writerow(header)
        print(f"[Visual-Log] logging events to {log_csv}")
    # ▲▲▲ CSV ログ初期化ここまで ▲▲▲

    pygame.init()
    screen=pygame.display.set_mode((WIDTH,HEIGHT))
    pygame.display.set_caption("Cooking Game Visual")
    clock=pygame.time.Clock()
    font = load_font(20) or pygame.font.SysFont(None,20)
    big  = load_font(32) or pygame.font.SysFont(None,32)
    time_scale=1.0


    class Runner:
        def __init__(self, idx:int):
            self.idx=idx; self.color=TEAM_COLORS[idx % len(TEAM_COLORS)]
            self.pos=list(team_wait_pos[idx])
            self.state="idle"
            self.target_pos=list(self.pos); self.target_res=None; self.lane=None
            self.picked=False
        def set_target(self, pos, st): self.target_pos=list(pos); self.state=st
        def move(self, dt):
            if self.state not in ("to_shelf","to_register","returning"): return
            x,y=self.pos; tx,ty=self.target_pos
            dx,dy=tx-x, ty-y; dist=(dx*dx+dy*dy)**0.5
            if dist<1e-6: self.pos=[tx,ty]; return
            step=RUN_SPEED*dt
            if step>=dist: self.pos=[tx,ty]
            else: self.pos=[x+dx/dist*step, y+dy/dist*step]
        def at_target(self)->bool:
            x,y=self.pos; tx,ty=self.target_pos
            return ( (x-tx)**2 + (y-ty)**2 )**0.5 < 1.0
        def draw(self,surf):
            import pygame
            pygame.draw.circle(surf, self.color, (int(self.pos[0]),int(self.pos[1])), 11)
            if self.picked:
                pygame.draw.circle(surf, (0,0,0), (int(self.pos[0]),int(self.pos[1])), 13,2)

    runners=[Runner(i) for i in range(len(names))]
    team_active=[True]*len(names)
    lane_queues=[[],[],[]]
    lane_serving=[None,None,None]
    lane_serv_rem=[0.0,0.0,0.0]
    visual_step_logs = [[] for _ in range(len(names))]

    def all_stock_empty(): return sum(stock.values())==0
    def moving_or_queue():
        if any(r.state in ("to_shelf","to_register","queue_wait","serving","returning") for r in runners): return True
        if any(lane_queues): return True
        if any(s is not None for s in lane_serving): return True
        return False
    def obs_for(i:int)->Dict:
        return {"stock":stock.copy(), "me":teams[i].inventory.copy(), "team_count":team_count}
    def decide(i:int):
        r=runners[i]
        if not team_active[i]: return
        if all_stock_empty(): r.state="stopped"; return
        a=policies[i].act(obs_for(i), mask_zero_stock=True)
        if a==A_SKIP:
            team_active[i]=False; r.state="stopped"; r.picked=False; r.target_res=None; r.lane=None; return
        res=RESOURCE_LIST[a]; r.target_res=res; r.picked=False
        r.set_target(res_center[res], "to_shelf")

    running=True; show_result=False; final=None
    while running:
        import pygame
        dt=clock.tick(60)/1000.0; dt*=time_scale
        sim_time += dt  # シミュレーション時間を進める（CSV用）
        for e in pygame.event.get():
            if e.type==pygame.QUIT: running=False
            elif e.type==pygame.KEYDOWN and e.key==pygame.K_SPACE:
                time_scale = 3.0 if time_scale==1.0 else 1.0
        if not show_result:
            for r in runners: r.move(dt)
            for i,r in enumerate(runners):
                if r.state=="idle" and team_active[i] and not all_stock_empty(): decide(i)
                if r.state=="to_shelf" and r.target_res is not None and stock.get(r.target_res,0)<=0:
                    a=policies[i].act(obs_for(i), mask_zero_stock=True)
                    if a==A_SKIP:
                        r.set_target(team_wait_pos[i], "returning"); r.target_res=None; r.picked=False; continue
                    newres=RESOURCE_LIST[a]
                    r.target_res=newres
                    r.set_target(res_center[newres], "to_shelf")
                if r.state=="to_shelf" and r.at_target():
                    res=r.target_res
                    if res is not None and stock.get(res,0)>0:
                        if flags[i]:
                            s_before,_,_ = score_inventory(teams[i].inventory.copy(), team_count)
                            obs_before = obs_for(i)
                        stock[res]-=1
                        teams[i].inventory[res]+=1
                        teams[i].picks.append(res)
                        r.picked=True
                        for u in shelf_units[res]:
                            if u["alive"]: u["alive"]=False; break
                        if flags[i]:
                            s_after,_,_ = score_inventory(teams[i].inventory.copy(), team_count)
                            reward = s_after - s_before
                            obs_after = obs_for(i)
                            a_idx = RESOURCE_LIST.index(res)
                            visual_step_logs[i].append(
                                (clone_obs_for_log(obs_before), a_idx, float(reward), clone_obs_for_log(obs_after))
                            )

                        # ▼▼▼ ここで CSV に 1 行書く ▼▼▼
                        if csv_writer is not None:
                            event_step += 1
                            # 今残っている食材の名前だけを簡易的に列挙
                            left_names = [k for k in RESOURCE_LIST if stock.get(k,0) > 0]
                            row = [
                                event_step,
                                f"{sim_time:.3f}",
                                names[i],
                                int(flags[i]),      # 1 = 学習系AI, 0 = Bot
                                res,
                                ",".join(left_names)
                            ]
                            row += [stock.get(k,0) for k in RESOURCE_LIST]
                            csv_writer.writerow(row)
                        # ▲▲▲ CSV 書き込みここまで ▲▲▲

                    else:
                        r.picked=False
                    lane = min(range(3), key=lambda L: len(lane_queues[L]) + (1 if lane_serving[L] is not None else 0))
                    r.lane=lane; r.set_target(register_pos[lane], "to_register")

                if r.state=="to_register" and r.at_target():
                    lane=r.lane or 0
                    if lane_serving[lane] is None and not lane_queues[lane]:
                        lane_serving[lane]=i; lane_serv_rem[lane]=random.uniform(SERVICE_TIME_MIN,SERVICE_TIME_MAX)
                        r.state="serving"; r.pos=list(register_pos[lane])
                    else:
                        lane_queues[lane].append(i); r.state="queue_wait"
                if r.state=="returning" and r.at_target():
                    r.state="idle"; r.picked=False; r.target_res=None; r.lane=None
            for lane in range(3):
                idx=lane_serving[lane]
                if idx is not None:
                    lane_serv_rem[lane]-=dt
                    if lane_serv_rem[lane]<=0.0:
                        rr=runners[idx]; rr.set_target(team_wait_pos[idx],"returning")
                        lane_serving[lane]=None
                if lane_serving[lane] is None and lane_queues[lane]:
                    idx=lane_queues[lane].pop(0)
                    lane_serving[lane]=idx; lane_serv_rem[lane]=random.uniform(SERVICE_TIME_MIN,SERVICE_TIME_MAX)
                    rr=runners[idx]; rr.state="serving"; rr.pos=list(register_pos[lane])
            if all_stock_empty() and not moving_or_queue():
                results=[]
                for t in teams:
                    s,used,left=score_inventory(t.inventory.copy(), team_count)
                    results.append({"team":t.name,"score":s,"used":used,"leftovers":left,"picks":t.picks.copy()})
                final=sorted(results,key=lambda x:x["score"],reverse=True)
                show_result=True
        screen.fill(BG)
        pygame.draw.rect(screen,(230,230,230),(40,WAIT_Y-60,WIDTH-80,140))
        txt=(load_font(20) or font).render("Waiting area (Space: x3 speed)", True, (0,0,0))
        screen.blit(txt,(50, WAIT_Y-80))
        pygame.draw.rect(screen,(235,235,255),(AISLE_X-40,SHELF_Y_TOP-60, 80, SHELF_Y_BOTTOM-SHELF_Y_TOP+120))
        t=(load_font(20) or font).render("Ingredients", True, (0,0,80)); screen.blit(t,(AISLE_X-50,SHELF_Y_TOP-80))
        for res,units in shelf_units.items():
            for u in units:
                if not u["alive"]: continue
                pygame.draw.circle(screen,(255,255,255),(int(u["x"]),int(u["y"])),10)
                pygame.draw.circle(screen,(150,150,150),(int(u["x"]),int(u["y"])),10,1)
                ch=(ING_JP.get(res,res)[0])
                t=(load_font(16) or font).render(ch, True, (0,0,0))
                screen.blit(t,(int(u["x"])-5,int(u["y"])-7))
        for j,(x,y) in enumerate(register_pos):
            pygame.draw.rect(screen,(255,240,200),(x-25,y-20,50,40))
            pygame.draw.rect(screen,(200,150,80),(x-25,y-20,50,40),2)
            t=(load_font(16) or font).render(f"REG{j+1}", True, (80,40,0)); screen.blit(t,(x-22,y-7))

        # ▼ 待機場の下：各チームの「作った料理」＋「保有素材アイコン」を並べて表示
        for i, (x, y) in enumerate(team_wait_pos):
            pygame.draw.circle(screen, TEAM_COLORS[i % len(TEAM_COLORS)], (int(x), int(y)), 8)
            label = names[i] + ("" if team_active[i] else "(stop)")
            t = (load_font(16) or font).render(label, True, (0, 0, 0))
            screen.blit(t, (x - 35, y + 10))

            s, used, left = score_inventory(teams[i].inventory.copy(), team_count)
            line_y = y + 28
            any_recipe = False
            for r, c in used.items():
                if c <= 0: continue
                any_recipe=True
                text = f"{RECIPE_JP.get(r, r)}×{c}"
                tt = (load_font(16) or font).render(text, True, (0, 0, 0))
                screen.blit(tt, (x - 70, line_y))
                line_y += 18
            if not any_recipe:
                tt = (load_font(16) or font).render("-", True, (0, 0, 0))
                screen.blit(tt, (x - 70, line_y))
                line_y += 18

            # 保有素材アイコン（円＋頭文字）を横並びで
            inv = teams[i].inventory
            icon_y = line_y + 6
            icon_x = x - 90
            step = 16
            for res in RESOURCE_LIST:
                cnt = inv.get(res,0)
                if cnt<=0: continue
                # 1個につき1点ではなく、「所持数」を数字でも出す
                pygame.draw.circle(screen,(255,255,255),(int(icon_x), int(icon_y)),7)
                pygame.draw.circle(screen,(120,120,120),(int(icon_x), int(icon_y)),7,1)
                ch=(ING_JP.get(res,res)[0])
                t=(load_font(12) or font).render(ch, True, (0,0,0))
                screen.blit(t,(int(icon_x-4), int(icon_y-6)))
                # 数字
                t2=(load_font(12) or font).render(str(cnt), True, (0,0,0))
                screen.blit(t2,(int(icon_x+8), int(icon_y-6)))
                icon_y += step

        for r in runners: r.draw(screen)
        sx, sy = WIDTH-220, 20
        t=(load_font(20) or font).render("Stock", True, (0,0,0)); screen.blit(t,(sx,sy)); sy+=20
        for res in RESOURCE_LIST:
            v=stock.get(res,0)
            t=(load_font(18) or font).render(f"{ING_JP.get(res,res)}: {v}", True, (0,0,0))
            screen.blit(t,(sx,sy)); sy+=18

        if show_result and final is not None:
            box = pygame.Rect(WIDTH//2-360, HEIGHT//2-220, 720, 380)
            pygame.draw.rect(screen,(255,255,255),box); pygame.draw.rect(screen,(0,0,0),box,2)
            t=(load_font(28) or big).render("Final scores", True, (0,0,0)); screen.blit(t,(box.x+240, box.y+10))
            sy=box.y+55
            for r in final:
                expr = format_score_expression(r["used"], r["leftovers"], r["score"], team_count)
                line1 = f"{r['team']}: {r['score']}点  (取得素材 {len(r['picks'])}個)"
                t1=(load_font(20) or font).render(line1, True, (0,0,0)); screen.blit(t1,(box.x+20,sy)); sy+=22
                t2=(load_font(18) or font).render(expr, True, (40,40,40)); screen.blit(t2,(box.x+40,sy)); sy+=26
            t=(load_font(16) or font).render("Close the window to exit. (Space works)", True, (80,80,80))
            screen.blit(t,(box.x+220, box.y+box.height-30))

        # ★ここを while ループの一番最後に追加（if の「外」）
        pygame.display.flip()

    # ループを抜けたら CSV を閉じる
    if csv_file is not None:
        csv_file.close()
    pygame.quit()



# =========================
# Trainers (with opponent pool)
# =========================

def sample_opponents(pool: List[Tuple[str,Policy]], k:int, rng:random.Random)->List[Tuple[str,Policy]]:
    if not pool: return []
    if k<=0 or k>=len(pool): return pool[:]
    return rng.sample(pool, k)

def build_training_matchup(nr:int, ng:int, nl:int, learner_policies:List[Policy],
                           opp_pool: List[Tuple[str,Policy]], opp_k:int,
                           use_bots: bool, rng:random.Random):
    names=[]; flags=[]; policies=[]
    if use_bots:
        for i in range(nr): names.append(f"random{i+1}"); flags.append(False); policies.append(RandomBot())
        for i in range(ng): names.append(f"greedy{i+1}"); flags.append(False); policies.append(GreedyBot())
    opps = sample_opponents(opp_pool, opp_k, rng)
    for nm,pol in opps:
        names.append(nm); flags.append(True); policies.append(pol)
    for i,lp in enumerate(learner_policies):
        names.append(f"AI_L{i+1}"); flags.append(True); policies.append(lp)
    return names, flags, policies

@dataclass
class CEMConfig:
    population:int=40; elite_frac:float=0.2; noise_std:float=0.8; iters:int=20; episodes_per:int=3; seed:int=123

class CEMTrainer:
    def __init__(self, cfg:CEMConfig, nr:int, ng:int, nl:int, opp_pool, opp_k:int, use_bots:bool):
        self.cfg=cfg; self.rng=random.Random(cfg.seed)
        self.A=len(ACTION_LIST); self.D=feature_dim(); self.dim=self.A*self.D
        self.mu=[0.0]*self.dim; self.sigma=[cfg.noise_std]*self.dim
        self.nr=nr; self.ng=ng; self.nl=nl
        self.opp_pool=opp_pool; self.opp_k=opp_k; self.use_bots=use_bots

    def _sample(self)->List[float]:
        return [self.rng.gauss(m,s) for m,s in zip(self.mu,self.sigma)]

    def _evaluate(self, w:List[float]) -> Tuple[float,float]:
        # returns (avg_score_of_learners, avg_place_of_learners)
        learners=[LinearSoftmaxPolicy(w) for _ in range(self.nl)]
        scs=[]; pls=[]
        for ep in range(self.cfg.episodes_per):
            names,flags,policies = build_training_matchup(
                self.nr,self.ng,self.nl, learners, self.opp_pool, self.opp_k, self.use_bots, self.rng
            )
            env=EventEnv(names,flags,init_stock=DEFAULT_STOCK,team_count_for_scores=len(names),
                         seed=self.rng.randrange(10**9))
            res=env.run_episode(policies)
            # collect
            for i in range(self.nl):
                nm=f"AI_L{i+1}"
                row=[r for r in res["raw"] if r["team"]==nm][0]
                scs.append(row["score"])
                pls.append(res["places"][nm])
        mean_score = sum(scs)/len(scs) if scs else -1e9
        mean_place = sum(pls)/len(pls) if pls else 99.0
        return mean_score, mean_place

    def train(self)->Dict:
        hist=[]
        for it in range(self.cfg.iters):
            pop=[]
            for k in range(self.cfg.population):
                w=self._sample()
                msc, mpl = self._evaluate(w)
                # 主目的：高得点＆低順位（=1位に近い） → スカラー化
                fitness = msc - 5.0*(mpl-1.0)
                pop.append((w, fitness, msc, mpl))
            pop.sort(key=lambda x:x[1], reverse=True)
            elite=max(1,int(self.cfg.elite_frac*self.cfg.population))
            elites=pop[:elite]
            for i in range(self.dim):
                vals=[e[0][i] for e in elites]
                m=sum(vals)/len(vals)
                v=sum((x-m)**2 for x in vals)/len(vals) + 1e-6
                self.mu[i]=m; self.sigma[i]=v**0.5
            best=pop[0]
            avg_fit=sum(p[1] for p in pop)/len(pop)
            print(f"[CEM] iter {it+1}/{self.cfg.iters} fit(best/avg)={best[1]:.2f}/{avg_fit:.2f}  score={best[2]:.2f} place={best[3]:.2f}")
            hist.append({"iter":it,"fitness_best":best[1],"fitness_avg":avg_fit,"score_best":best[2],"place_best":best[3]})
        return {"weights":self.mu, "history":hist, "ai_type":"CEM"}

@dataclass
class GAConfig:
    population:int=60; elite:int=6; mutate_std:float=0.5; crossover_rate:float=0.5; iters:int=25; episodes_per:int=3; seed:int=42

class GATrainer:
    def __init__(self,cfg:GAConfig,nr:int,ng:int,nl:int,opp_pool,opp_k:int,use_bots:bool):
        self.cfg=cfg; self.rng=random.Random(cfg.seed)
        self.A=len(ACTION_LIST); self.D=feature_dim(); self.dim=self.A*self.D
        self.pop=[[self.rng.gauss(0,1.0) for _ in range(self.dim)] for __ in range(cfg.population)]
        self.nr=nr; self.ng=ng; self.nl=nl; self.opp_pool=opp_pool; self.opp_k=opp_k; self.use_bots=use_bots

    def _evaluate(self,w:List[float])->float:
        learners=[LinearSoftmaxPolicy(w) for _ in range(self.nl)]
        scs=[]; pls=[]
        for _ in range(self.cfg.episodes_per):
            names,flags,policies = build_training_matchup(self.nr,self.ng,self.nl,learners,self.opp_pool,self.opp_k,self.use_bots,self.rng)
            env=EventEnv(names,flags,init_stock=DEFAULT_STOCK,team_count_for_scores=len(names),seed=self.rng.randrange(10**9))
            res=env.run_episode(policies)
            for i in range(self.nl):
                nm=f"AI_L{i+1}"
                row=[r for r in res["raw"] if r["team"]==nm][0]
                scs.append(row["score"])
                pls.append(res["places"][nm])
        msc=sum(scs)/len(scs) if scs else -1e9
        mpl=sum(pls)/len(pls) if pls else 99.0
        return msc - 5.0*(mpl-1.0)

    def train(self):
        for it in range(self.cfg.iters):
            fitness=[]
            for ind in self.pop:
                fitness.append(self._evaluate(ind))
            ranked=sorted(zip(self.pop,fitness), key=lambda x:x[1], reverse=True)
            elites=[w for w,_ in ranked[:self.cfg.elite]]
            newpop=list(elites)
            while len(newpop)<self.cfg.population:
                pa,pb = random.sample(elites, 2)
                child=[]
                for a,b in zip(pa,pb):
                    if random.random()<self.cfg.crossover_rate: child.append((a+b)/2.0)
                    else: child.append(a)
                child=[c + random.gauss(0,self.cfg.mutate_std) for c in child]
                newpop.append(child)
            self.pop=newpop[:self.cfg.population]
            print(f"[GA] iter {it+1}/{self.cfg.iters} best={ranked[0][1]:.2f} avg={sum(fitness)/len(fitness):.2f}")
        return {"weights":ranked[0][0], "ai_type":"GA"}

@dataclass
class RLConfig:
    episodes:int=600; lr:float=0.02; gamma:float=0.98; seed:int=7; entropy_coef:float=0.01; baseline_momentum:float=0.9

class REINFORCETrainer:
    def __init__(self,cfg:RLConfig,nr:int,ng:int,nl:int,opp_pool,opp_k:int,use_bots:bool):
        self.cfg=cfg; self.rng=random.Random(cfg.seed)
        self.A=len(ACTION_LIST); self.D=feature_dim(); self.w=[0.0]*(self.A*self.D)
        self.nr=nr; self.ng=ng; self.nl=nl; self.opp_pool=opp_pool; self.opp_k=opp_k; self.use_bots=use_bots

    def _logits(self, obs: Dict)->List[float]:
        logits=[]
        for a in ACTIONS:
            phi=features(obs,a); start=a*self.D
            z=0.0
            for j,v in enumerate(phi): z += self.w[start+j]*v
            logits.append(z)
        return logits

    def train(self):
        baseline = 0.0
        for ep in range(self.cfg.episodes):
            # learners are clones (shared weights)
            class Sampler(Policy):
                def __init__(self, outer, traj_ref): self.o=outer; self.traj=traj_ref
                def act(self, obs, mask_zero_stock=True):
                    logits=self.o._logits(obs)
                    for i in range(len(RESOURCE_LIST)):
                        if obs["stock"].get(RESOURCE_LIST[i],0)<=0: logits[i]=-1e9
                    p=softmax(logits); r=random.random(); s=0.0; a=0
                    for i,pi in enumerate(p):
                        s+=pi
                        if r<=s: a=i; break
                    phis=[features(obs,i) for i in ACTIONS]
                    self.traj.append((phis,p,a))
                    return a
            trajs=[[] for _ in range(self.nl)]
            learners=[Sampler(self,trajs[i]) for i in range(self.nl)]
            names,flags,policies = build_training_matchup(self.nr,self.ng,self.nl,learners,self.opp_pool,self.opp_k,self.use_bots,self.rng)
            env=EventEnv(names,flags,init_stock=DEFAULT_STOCK,team_count_for_scores=len(names),seed=self.rng.randrange(10**9))
            res=env.run_episode(policies)
            # returns from logs if any (here we rely on terminal scores only -> per-learner advantage)
            # we construct pseudo-returns: everyone gets (score of that learner)
            for li in range(self.nl):
                nm=f"AI_L{li+1}"
                row=[r for r in res["raw"] if r["team"]==nm][0]
                ep_return = float(row["score"])
                baseline = self.cfg.baseline_momentum*baseline + (1.0-self.cfg.baseline_momentum)*ep_return
                for (phis,p,a) in trajs[li]:
                    adv = ep_return - baseline
                    grad=[0.0]*(self.A*self.D)
                    for j,val in enumerate(phis[a]): grad[a*self.D+j]+=val
                    for b in ACTIONS:
                        for j,val in enumerate(phis[b]): grad[b*self.D+j]-=p[b]*val
                    for i in range(len(self.w)): self.w[i] += self.cfg.lr * (adv * grad[i])
            if (ep+1)%50==0:
                places=[res["places"][f"AI_L{i+1}"] for i in range(self.nl)]
                avg_place=sum(places)/len(places)
                print(f"[RL] ep {ep+1}/{self.cfg.episodes} avg_place={avg_place:.2f} baseline={baseline:.2f}")
        return {"weights":self.w, "ai_type":"RL"}

@dataclass
class QConfig:
    episodes:int=1000; lr:float=0.05; gamma:float=0.98; eps:float=0.2; eps_decay:float=0.999; eps_min:float=0.05; seed:int=11

class QTrainer:
    def __init__(self,cfg:QConfig,nr:int,ng:int,nl:int,opp_pool,opp_k:int,use_bots:bool):
        self.cfg=cfg; self.rng=random.Random(cfg.seed)
        self.A=len(ACTION_LIST); self.D=feature_dim(); self.w=[0.0]*(self.A*self.D)
        self.nr=nr; self.ng=ng; self.nl=nl; self.opp_pool=opp_pool; self.opp_k=opp_k; self.use_bots=use_bots

    def q(self, obs: Dict, a:int)->float:
        phi=features(obs,a); start=a*self.D
        return sum(self.w[start+j]*phi[j] for j in range(self.D))
    def best_q(self, obs: Dict)->float:
        best=-1e18
        for a in ACTIONS:
            if a< len(RESOURCE_LIST) and obs["stock"].get(RESOURCE_LIST[a],0)<=0: continue
            q=self.q(obs,a); best=max(best,q)
        return best if best>-1e17 else 0.0
    def pick_eps_greedy(self, obs: Dict)->int:
        if random.random()<self.cfg.eps:
            valid=[i for i in ACTIONS if (i==A_SKIP or obs["stock"].get(RESOURCE_LIST[i],0)>0)]
            return random.choice(valid)
        best=-1e18; arg=0
        for a in ACTIONS:
            if a< len(RESOURCE_LIST) and obs["stock"].get(RESOURCE_LIST[a],0)<=0: continue
            q=self.q(obs,a)
            if q>best: best, arg = q, a
        return arg

    def train(self):
        for ep in range(self.cfg.episodes):
            class QActor(Policy):
                def __init__(self, outer): self.o=outer
                def act(self, obs, mask_zero_stock=True): return self.o.pick_eps_greedy(obs)
            learners=[QActor(self) for _ in range(self.nl)]
            names,flags,policies = build_training_matchup(self.nr,self.ng,self.nl,learners,self.opp_pool,self.opp_k,self.use_bots,self.rng)
            env=EventEnv(names,flags,init_stock=DEFAULT_STOCK,team_count_for_scores=len(names),seed=self.rng.randrange(10**9))
            res=env.run_episode(policies)
            # simple terminal TD: boost towards terminal score
            for li in range(self.nl):
                nm=f"AI_L{li+1}"
                row=[r for r in res["raw"] if r["team"]==nm][0]
                R = float(row["score"])
                # do one fictitious TD step using empty obs as baseline
                # (for brevity; proper step logs omitted in this lightweight variant)
                # push up all actions that increase features in a neutral obs
                obs0={"stock":{k:0 for k in RESOURCE_LIST},"me":{k:0 for k in RESOURCE_LIST},"team_count":len(names)}
                for a in ACTIONS:
                    phi=features(obs0,a); start=a*self.D
                    q_sa = self.q(obs0,a)
                    delta = (R - q_sa)
                    for j in range(self.D): self.w[start+j] += self.cfg.lr * delta * phi[j]
            self.cfg.eps = max(self.cfg.eps_min, self.cfg.eps*self.cfg.eps_decay)
            if (ep+1)%100==0: print(f"[Q] episode {ep+1}/{self.cfg.episodes} eps={self.cfg.eps:.3f}")
        return {"weights":self.w, "ai_type":"Q"}

# ---- NN Unsupervised + CEM Head ----

@dataclass
class NNUnsupConfig:
    epochs:int=20; lr:float=0.01; hidden:int=64; seed:int=17
    cem_population:int=200; cem_iters:int=80; cem_eps:int=4

class NNUnsupTrainer:
    def __init__(self,cfg:NNUnsupConfig):
        self.cfg=cfg; self.rng=random.Random(cfg.seed)
        self.in_dim = 14; self.h = cfg.hidden
        def randw(m,n): 
            return [[self.rng.uniform(-0.1,0.1) for _ in range(n)] for __ in range(m)]
        self.W1 = randw(self.h, self.in_dim)
        self.b1 = [0.0]*self.h
        self.W2 = randw(self.in_dim, self.h)
        self.b2 = [0.0]*self.in_dim

    def _enc(self, x: List[float])->List[float]:
        h=[0.0]*self.h
        for i in range(self.h):
            z=self.b1[i]
            for j in range(self.in_dim): z += self.W1[i][j]*x[j]
            h[i]=math.tanh(z)
        return h
    def _dec(self, h: List[float])->List[float]:
        y=[0.0]*self.in_dim
        for i in range(self.in_dim):
            z=self.b2[i]
            for j in range(self.h): z += self.W2[i][j]*h[j]
            y[i]=z
        return y
    def _ae_step(self, x: List[float]):
        h=self._enc(x); y=self._dec(h)
        dy=[y[i]-x[i] for i in range(self.in_dim)]
        for i in range(self.in_dim):
            for j in range(self.h):
                self.W2[i][j] -= self.cfg.lr * dy[i]*h[j]
            self.b2[i] -= self.cfg.lr * dy[i]
        dh=[0.0]*self.h
        for j in range(self.h):
            s=0.0
            for i in range(self.in_dim): s += self.W2[i][j]*dy[i]
            dh[j]= (1.0 - h[j]*h[j]) * s
        for i in range(self.h):
            for j in range(self.in_dim):
                self.W1[i][j] -= self.cfg.lr * dh[i]*x[j]
            self.b1[i] -= self.cfg.lr * dh[i]
    def _sample_states(self, n:int)->List[List[float]]:
        data=[]
        for _ in range(n):
            stock={k:self.rng.randint(0,DEFAULT_STOCK[k]) for k in RESOURCE_LIST}
            me={k:self.rng.randint(0,DEFAULT_STOCK[k]) for k in RESOURCE_LIST}
            x = norm_stock(vec_from_dict(stock)) + norm_stock(vec_from_dict(me))
            data.append(x)
        return data
    def pretrain(self):
        data=self._sample_states(400)
        for ep in range(self.cfg.epochs):
            self.rng.shuffle(data)
            for x in data: self._ae_step(x)
            if (ep+1)%2==0: print(f"[NN_unsup] pretrain epoch {ep+1}/{self.cfg.epochs}")
    def _encode_obs(self, obs: Dict)->List[float]:
        x = norm_stock(vec_from_dict(obs["stock"])) + norm_stock(vec_from_dict(obs["me"]))
        return self._enc(x)
    def train_head_cem(self)->Dict:
        A=len(ACTION_LIST); H=self.h; dim=A*H
        mu=[0.0]*dim; sigma=[0.5]*dim; rng=self.rng
        def sample(): return [rng.gauss(m,s) for m,s in zip(mu,sigma)]
        def eval_head(w)->float:
            names=["random1","greely1","AI"]; flags=[False,False,True]
            class NNHead(Policy):
                def __init__(self, outer, w): self.o=outer; self.w=w; self.A=A; self.H=H
                def act(self, obs, mask_zero_stock=True):
                    h=self.o._encode_obs(obs)
                    logits=[]
                    for a in range(self.A):
                        start=a*self.H; z=0.0
                        for j in range(self.H): z+= self.w[start+j]*h[j]
                        if mask_zero_stock and a< len(RESOURCE_LIST) and obs["stock"].get(RESOURCE_LIST[a],0)<=0:
                            z=-1e9
                        logits.append(z)
                    p=softmax(logits); r=random.random(); s=0.0
                    for i,pi in enumerate(p):
                        s+=pi
                        if r<=s: return i
                    return len(p)-1
            policies=[RandomBot(), GreedyBot(), NNHead(self,w)]
            env=EventEnv(names,flags,init_stock=DEFAULT_STOCK,team_count_for_scores=5,seed=self.rng.randrange(10**9))
            res=env.run_episode(policies)
            return [r["score"] for r in res["raw"] if r["team"]=="AI"][0]
        for it in range(self.cfg.cem_iters):
            pop=[]
            for k in range(self.cfg.cem_population):
                w=sample()
                scs=[eval_head(w) for _ in range(self.cfg.cem_eps)]
                pop.append((w, sum(scs)/len(scs)))
            pop.sort(key=lambda x:x[1], reverse=True)
            elite=max(1,self.cfg.cem_population//5)
            elites=pop[:elite]
            for i in range(dim):
                vals=[e[0][i] for e in elites]
                m=sum(vals)/len(vals)
                v=sum((x-m)**2 for x in vals)/len(vals)+1e-6
                mu[i]=m; sigma[i]=v**0.5
            print(f"[NN_unsup] head CEM iter {it+1}/{self.cfg.cem_iters} best={pop[0][1]:.2f}")
        return {"encoder":{"W1":self.W1,"b1":self.b1,"W2":self.W2,"b2":self.b2,"hidden":self.h},
                "head":{"weights":mu,"type":"linear_softmax"}, "ai_type":"NN"}

# =========================
# League (round-robin-ish)
# =========================

def league(rounds:int, include_bots:bool=True):
    pool = load_cookai_pool(True, [])
    if len(pool)<2 and not include_bots:
        print("Need >=2 cookai or enable bots"); return
    names=[nm for nm,_ in pool]
    stats={nm:{"scores":[], "places":[]} for nm in names}
    for r in range(rounds):
        # sample 5 players if available, else min(len(pool),5). fill with bots if needed.
        k = min(5, max(2, len(pool)))
        picks = random.sample(pool, k) if len(pool)>=k else pool[:]
        tm_names=[nm for nm,_ in picks]; policies=[pol for _,pol in picks]; flags=[True]*len(picks)
        if include_bots:
            policies = policies + [RandomBot(), GreedyBot()]
            tm_names = tm_names + ["random","greedy"]
            flags = flags + [False, False]
        env=EventEnv(tm_names, flags, init_stock=DEFAULT_STOCK, team_count_for_scores=len(tm_names), seed=7777+r)
        res=env.run_episode(policies)
        for nm,_ in picks:
            stats[nm]["scores"].append([rr for rr in res["raw"] if rr["team"]==nm][0]["score"])
            stats[nm]["places"].append(res["places"][nm])
    print(f"=== League ({rounds} rounds) ===")
    for nm in names:
        scs=stats[nm]["scores"]; pls=stats[nm]["places"]
        if not scs: continue
        avg=sum(scs)/len(scs); p1=sum(1 for p in pls if p==1)/len(pls)*100.0
        p2=sum(1 for p in pls if p==2)/len(pls)*100.0
        p3=sum(1 for p in pls if p==3)/len(pls)*100.0
        print(f"{nm:>18s} : avg {avg:.2f} pts, 1st {p1:.1f}%, 2nd {p2:.1f}%, 3rd {p3:.1f}%")

# =========================
# CLI
# =========================

def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest="cmd")

    ap_train=sub.add_parser("train")
    ap_train.add_argument("--mode", choices=["cem","ga","rl","q","nn_unsup"], default="cem")
    ap_train.add_argument("--episodes", type=int, default=400)
    ap_train.add_argument("--population", type=int, default=40)
    ap_train.add_argument("--iters", type=int, default=20)
    # self-play options
    ap_train.add_argument("--nr", type=int, default=TRAIN_NUM_RANDOM)
    ap_train.add_argument("--ng", type=int, default=TRAIN_NUM_GREEDY)
    ap_train.add_argument("--nl", type=int, default=TRAIN_NUM_LEARNERS)
    ap_train.add_argument("--opp", choices=["auto","none"], default="auto")
    ap_train.add_argument("--opp_files", nargs="*", default=[])
    ap_train.add_argument("--opp_k", type=int, default=3)
    ap_train.add_argument("--no_bots", action="store_true")

    ap_play=sub.add_parser("play")
    ap_play.add_argument("-all", type=int, default=5)
    ap_play.add_argument("--ai_files", nargs="*", default=[])

    ap_vis=sub.add_parser("visual")
    ap_vis.add_argument("-all", type=int, default=5)
    ap_vis.add_argument("--ai_files", nargs="*", default=[])
    ap_vis.add_argument(
        "--log_csv",
        type=str,
        default=None,
        help="visual 実行中のイベントを CSV に書き出すファイル名（例: visual_events.csv）"
    )


    ap_eval=sub.add_parser("eval")
    ap_eval.add_argument("-all", type=int, default=5)
    ap_eval.add_argument("--times", type=int, default=100)
    ap_eval.add_argument("--ai_files", nargs="*", default=[])

    ap_league=sub.add_parser("league")
    ap_league.add_argument("--rounds", type=int, default=200)
    ap_league.add_argument("--no_bots", action="store_true")

    args=ap.parse_args()

    if args.cmd=="train":
        opp_pool = load_cookai_pool(auto=(args.opp=="auto"), files=args.opp_files)
        use_bots = (not args.no_bots)
        nr,ng,nl = args.nr, args.ng, args.nl
        mode=args.mode
        if mode=="cem":
            cfg=CEMConfig(population=args.population, iters=args.iters, episodes_per=3)
            out=CEMTrainer(cfg,nr,ng,nl,opp_pool,args.opp_k,use_bots).train()
            ai={"ai_type":"CEM","weights":out["weights"],"meta":{"mode":"cem","population":cfg.population,"iters":cfg.iters,
                                                                 "nr":nr,"ng":ng,"nl":nl,"opp_k":args.opp_k,"use_bots":use_bots}}
            save_cookai(ai,"AI_CEM")
        elif mode=="ga":
            cfg=GAConfig(population=args.population, iters=args.iters, episodes_per=3)
            out=GATrainer(cfg,nr,ng,nl,opp_pool,args.opp_k,use_bots).train()
            ai={"ai_type":"GA","weights":out["weights"],"meta":{"mode":"ga","population":cfg.population,"iters":cfg.iters,
                                                                "nr":nr,"ng":ng,"nl":nl,"opp_k":args.opp_k,"use_bots":use_bots}}
            save_cookai(ai,"AI_GA")
        elif mode=="rl":
            cfg=RLConfig(episodes=args.episodes)
            out=REINFORCETrainer(cfg,nr,ng,nl,opp_pool,args.opp_k,use_bots).train()
            ai={"ai_type":"RL","weights":out["weights"],"meta":{"mode":"rl","episodes":cfg.episodes,
                                                                "nr":nr,"ng":ng,"nl":nl,"opp_k":args.opp_k,"use_bots":use_bots}}
            save_cookai(ai,"AI_RL")
        elif mode=="q":
            cfg=QConfig(episodes=args.episodes)
            out=QTrainer(cfg,nr,ng,nl,opp_pool,args.opp_k,use_bots).train()
            ai={"ai_type":"Q","weights":out["weights"],"meta":{"mode":"q","episodes":cfg.episodes,
                                                               "nr":nr,"ng":ng,"nl":nl,"opp_k":args.opp_k,"use_bots":use_bots}}
            save_cookai(ai,"AI_Q")
        elif mode=="nn_unsup":
            cfg=NNUnsupConfig()
            tr=NNUnsupTrainer(cfg); tr.pretrain()
            out=tr.train_head_cem()
            ai={"ai_type":"NN", **out, "meta":{"mode":"nn_unsup"}}
            save_cookai(ai,"AI_NN")
        else:
            print("unknown mode")

    elif args.cmd=="play":
        play_all(args.__dict__["all"], args.ai_files)

    elif args.cmd=="visual":
        visual_all(args.__dict__["all"], args.ai_files, log_csv=args.log_csv)


    elif args.cmd=="eval":
        play_times(args.__dict__["all"], args.times, args.ai_files)

    elif args.cmd=="league":
        league(args.rounds, include_bots=not args.no_bots)

    else:
        print(__doc__)

if __name__=="__main__":
    main()
