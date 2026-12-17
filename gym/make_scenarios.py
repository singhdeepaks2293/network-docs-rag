import json
from pathlib import Path
BGP=[("wrong remote-AS","show ip bgp neighbors"),("MD5 authentication mismatch","show ip bgp neighbors"),("eBGP TTL multihop missing","show ip bgp neighbors"),("ACL blocking TCP 179","show access-lists"),("missing route to peer","show ip route"),("interface down","show ip interface brief"),("BFD session down","show bfd neighbors"),("LDP neighbor down","show mpls ldp neighbor")]
OSPF=[("OSPF area mismatch","show ospf interface"),("OSPF MTU mismatch","show interfaces"),("hello dead timer mismatch","show ospf interface"),("OSPF authentication mismatch","show ospf interface"),("interface down","show interfaces")]
def cands(pool,true):
    items=[{"cause":c,"check":cmd,"disruptive":False} for c,cmd in pool]
    i=[x["cause"] for x in items].index(true); return items[i+1:]+items[:i+1]
def sc(id,vendor,proto,state,true,signals,evidence,split="train"):
    pool=BGP if proto in ("BGP","LDP","BFD") else OSPF
    return {"id":id,"vendor":vendor,"protocol":proto,"state":state,"true_cause":true,"signals":signals,"evidence":"SIMULATED evidence: "+evidence,"candidates":cands(pool,true),"correct_check_sequence":[x["check"] for x in cands(pool,true) if x["cause"]==true],"split":split}
S=[
sc("cisco-bgp-wrong-as","cisco","BGP","Active","wrong remote-AS",["remote-as","notification","bad-peer-as"],"show ip bgp summary neighbor Active %BGP-5-ADJCHANGE notification bad-peer-as remote-as mismatch"),
sc("cisco-bgp-md5","cisco","BGP","Active","MD5 authentication mismatch",["md5","authentication","tcp-reset"],"BGP Active md5 authentication failure tcp-reset"),
sc("cisco-bgp-ttl","cisco","BGP","Active","eBGP TTL multihop missing",["ttl","multihop","loopback","hops"],"BGP Active loopback peer ttl expires multihop hops"),
sc("cisco-bgp-acl","cisco","BGP","Active","ACL blocking TCP 179",["acl","179","blocked","firewall"],"BGP Active acl blocked tcp 179 firewall"),
sc("juniper-bgp-route","juniper","BGP","Active","missing route to peer",["no-route","unreachable","peer-address"],"BGP Active no-route unreachable peer-address"),
sc("juniper-ospf-area","juniper","OSPF","Down","OSPF area mismatch",["area","hello","ignored"],"OSPF Down hello ignored area mismatch"),
sc("juniper-ospf-mtu","juniper","OSPF","ExStart","OSPF MTU mismatch",["mtu","exstart","dbd"],"OSPF ExStart mtu dbd exchange stuck"),
sc("cisco-ospf-timers","cisco","OSPF","Down","hello dead timer mismatch",["hello","dead","timer"],"OSPF Down hello dead timer mismatch"),
sc("cisco-ospf-auth","cisco","OSPF","Down","OSPF authentication mismatch",["authentication","key","hello-rejected"],"OSPF Down authentication key hello-rejected"),
sc("nokia-interface-down","nokia","BGP","Idle","interface down",["interface","down","link"],"BGP Idle interface down link failure"),
sc("nokia-bfd-down","nokia","BFD","Down","BFD session down",["bfd","down","timer"],"BFD Down bfd timer session failure"),
sc("cisco-ldp-down","cisco","LDP","Down","LDP neighbor down",["ldp","label","neighbor"],"LDP Down ldp label neighbor session failure"),
sc("heldout-nokia-bgp-acl","nokia","BGP","Active","ACL blocking TCP 179",["acl","179","blocked","firewall"],"show router bgp summary Active acl blocked tcp 179 firewall","heldout"),
sc("heldout-cisco-ospf-mtu","cisco","OSPF","ExStart","OSPF MTU mismatch",["mtu","exstart","dbd"],"OSPF neighbor ExStart mtu dbd stuck","heldout"),
sc("heldout-juniper-bgp-as","juniper","BGP","Active","wrong remote-AS",["remote-as","notification","bad-peer-as"],"BGP Active notification bad-peer-as remote-as","heldout"),
sc("heldout-cisco-bfd","cisco","BFD","Down","BFD session down",["bfd","down","timer"],"BFD Down bfd timer failure","heldout"),
]
Path("gym/scenarios.json").write_text(json.dumps(S,indent=2))
print(len(S),"scenarios")
