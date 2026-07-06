import traci

sumo_cmd = [
    "sumo",
    "-c", "multi_intersection.sumocfg"
]

traci.start(sumo_cmd)
print("TLS IDs:", traci.trafficlight.getIDList())
traci.close()
