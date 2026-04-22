def hebbian(samples):
    w1 = w2 = b = 0    
    for x1, x2, y in samples:
        w1 += x1 * y
        w2 += x2 * y
        b += y        
        print(f"Input: ({x1},{x2})  Target: {y}  Weights: ({w1},{w2},{b})")
# Logic Gates
gates = {
    "AND":  [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,-1)],
    "OR":   [(1,1,1),(1,-1,1),(-1,1,1),(-1,-1,-1)],
    "NAND": [(1,1,-1),(1,-1,1),(-1,1,1),(-1,-1,1)],
    "NOR":  [(1,1,-1),(1,-1,-1),(-1,1,-1),(-1,-1,1)],
    "XOR":  [(1,1,-1),(1,-1,1),(-1,1,1),(-1,-1,-1)],
    "XNOR": [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]
}
for name, data in gates.items():
    print("\n", name, "Gate")
    hebbian(data)