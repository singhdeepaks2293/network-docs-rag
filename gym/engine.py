"""RL fault-injection gym. Synthetic evidence only. Never touches a device.
Contextual bandit re-ranks candidate causes/checks that already exist in scenarios/docs.
Environment interface: reset(scenario) then step(check) reveals a result; a future containerlab adapter can implement the same interface."""
import json, random, re
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
SCENARIOS=BASE/"gym"/"scenarios.json"
POLICIES=BASE/"data"/"policies"
DISRUPTIVE=re.compile(r"\b(clear|debug|reset|restart|reload)\b",re.I)

def load_scenarios(): return json.loads(SCENARIOS.read_text())
def signals_of(scenario): return list(scenario.get("signals") or [])

class Environment:
    """One fault-injection episode. Evidence is simulated; no device, no credentials."""
    def __init__(self,scenario,step_limit=8): self.scenario=scenario; self.step_limit=step_limit; self.steps=0; self.done=False
    def reset(self): self.steps=0; self.done=False; return {"vendor":self.scenario["vendor"],"protocol":self.scenario["protocol"],"state":self.scenario["state"],"evidence":self.scenario["evidence"],"signals":signals_of(self.scenario),"candidates":self.scenario["candidates"]}
    def step(self,check):
        self.steps+=1; reward=-0.1; invented=True; correct=False
        for cand in self.scenario["candidates"]:
            if cand["check"]==check:
                invented=False; correct=(cand["cause"]==self.scenario["true_cause"])
        if invented: reward-=2.0
        if DISRUPTIVE.search(check or ""): reward-=2.0
        if correct: reward+=3.0; self.done=True
        if self.steps>=self.step_limit: self.done=True; reward-=1.0
        result="check supports true cause" if correct else "check does not support that cause"
        return {"result":result,"reward":reward,"done":self.done,"correct":correct,"steps":self.steps}

class BanditPolicy:
    def __init__(self,weights=None): self.weights=weights or {}
    def score(self,scenario,candidate):
        total=0.0
        for sig in signals_of(scenario): total+=float((self.weights.get(sig) or {}).get(candidate["cause"],0.0))
        ctx=scenario["protocol"]+":"+scenario["state"]
        total+=float((self.weights.get(ctx) or {}).get(candidate["cause"],0.0))*0.25
        return total
    def rank(self,scenario):
        return sorted(scenario["candidates"],key=lambda c:-self.score(scenario,c))
    def update(self,scenario,cause,reward,lr=0.35):
        for sig in signals_of(scenario)+[scenario["protocol"]+":"+scenario["state"]]:
            bucket=self.weights.setdefault(sig,{}); bucket[cause]=round(float(bucket.get(cause,0.0))+lr*reward,4)

def evaluate(policy,scenarios):
    if not scenarios: return {"accuracy":0,"avg_checks":0,"n":0}
    correct=0; checks=0
    for sc in scenarios:
        ranked=policy.rank(sc) if policy else list(sc["candidates"])
        causes=[c["cause"] for c in ranked]
        if causes and causes[0]==sc["true_cause"]: correct+=1
        checks+=(causes.index(sc["true_cause"])+1 if sc["true_cause"] in causes else len(causes)+1)
    return {"accuracy":round(correct/len(scenarios),4),"avg_checks":round(checks/len(scenarios),3),"n":len(scenarios)}

def latest_policy():
    files=sorted(POLICIES.glob("policy-*.json"))
    return json.loads(files[-1].read_text()) if files else None

def train(episodes=2000,seed=42,policies_dir=None):
    rng=random.Random(seed); scenarios=load_scenarios()
    train_set=[s for s in scenarios if s["split"]=="train"]; held=[s for s in scenarios if s["split"]=="heldout"]
    policy=BanditPolicy(); total_reward=0.0; history=[]; window=[]
    for ep in range(episodes):
        sc=rng.choice(train_set); env=Environment(sc); state=env.reset()
        epsilon=max(0.02,0.35*(1-ep/max(episodes,1)))
        ranked=policy.rank(sc)
        chosen=rng.choice(sc["candidates"]) if rng.random()<epsilon else ranked[0]
        outcome=env.step(chosen["check"])
        reward=1.0 if chosen["cause"]==sc["true_cause"] else -0.6
        if DISRUPTIVE.search(chosen["check"]): reward-=2.0
        policy.update(sc,chosen["cause"],reward); total_reward+=outcome["reward"]; window.append(reward)
        if (ep+1)%100==0:
            ev=evaluate(policy,held); history.append({"episode":ep+1,"avg_reward":round(sum(window)/len(window),4),"heldout_top1":ev["accuracy"],"heldout_avg_checks":ev["avg_checks"]}); window=[]
    baseline=evaluate(None,held); bandit=evaluate(policy,held)
    policies=Path(policies_dir) if policies_dir else POLICIES; policies.mkdir(parents=True,exist_ok=True)
    existing=sorted(policies.glob("policy-v*.json")); version="v"+str(len(existing)+1)
    artifact={"version":version,"status":"shadow","seed":seed,"episodes":episodes,"train_scenarios":len(train_set),"heldout_scenarios":len(held),"baseline_heldout":baseline,"bandit_heldout":bandit,"beats_baseline":bandit["accuracy"]>baseline["accuracy"] or (bandit["accuracy"]==baseline["accuracy"] and bandit["avg_checks"]<baseline["avg_checks"]),"weights":policy.weights,"training_history":history,"history_note":"deterministic re-run seed 42; checkpoints every 100 episodes; original run stored no per-episode history","note":"Synthetic evidence only. Re-ranks existing candidate causes/checks; never invents a cause or command, never executes on a device."}
    path=policies/("policy-"+version+".json"); path.write_text(json.dumps(artifact,indent=2))
    artifact["path"]=str(path); return artifact

def gym_cli(args,rag=None):
    scenarios=load_scenarios(); held=[s for s in scenarios if s["split"]=="heldout"]
    if args.gym_cmd=="train": return train(args.episodes,args.seed)
    if args.gym_cmd=="eval":
        pol=latest_policy()
        if not pol: return {"error":"no policy yet, run gym train","baseline_heldout":evaluate(None,held)}
        return {"version":pol["version"],"status":pol.get("status"),"baseline_heldout":evaluate(None,held),"bandit_heldout":evaluate(BanditPolicy(pol.get("weights") or {}),held)}
    if args.gym_cmd=="promote":
        path=policies/("policy-"+args.version+".json")
        if not path.exists(): return {"promoted":False,"error":"policy not found: "+str(path)}
        pol=json.loads(path.read_text()); base=evaluate(None,held); band=evaluate(BanditPolicy(pol.get("weights") or {}),held)
        beats=band["accuracy"]>base["accuracy"] or (band["accuracy"]==base["accuracy"] and band["avg_checks"]<base["avg_checks"])
        if not beats: return {"promoted":False,"error":"policy does not beat baseline on held-out scenarios","baseline_heldout":base,"bandit_heldout":band}
        policies=Path(policies_dir) if policies_dir else POLICIES; policies.mkdir(parents=True,exist_ok=True); (POLICIES/"active.json").write_text(json.dumps({"version":args.version,"status":"promoted","baseline_heldout":base,"bandit_heldout":band},indent=2))
        pol["status"]="promoted"; path.write_text(json.dumps(pol,indent=2))
        return {"promoted":True,"version":args.version,"baseline_heldout":base,"bandit_heldout":band}
    if args.gym_cmd=="rollback":
        active=POLICIES/"active.json"
        if active.exists(): active.unlink()
        return {"rolled_back":True,"active":"baseline"}
    pol=latest_policy(); active=POLICIES/"active.json"
    return {"scenarios":len(scenarios),"train":len([s for s in scenarios if s["split"]=="train"]),"heldout":len(held),"latest_policy":({k:pol.get(k) for k in ("version","status","episodes","baseline_heldout","bandit_heldout","beats_baseline")} if pol else None),"active":(json.loads(active.read_text()) if active.exists() else "baseline (shadow only)"),"feedback":(rag.store.feedback_stats() if rag else None),"limits":"Synthetic evidence only; not real-device proof. No production credentials, devices or egress."}
