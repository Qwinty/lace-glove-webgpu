"""How the ring sits on its finger: turned about the finger, and leaning a little so that the shank passes squarely behind it."""
import json
import numpy as np


def ring_q():
    c = json.load(open('tools/light.json'))
    a, t = c['ring_roll'], np.radians(c.get('ring_lean', 0))
    roll = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    u = np.array([-.5, 0, .85])
    u /= np.linalg.norm(u)
    y = np.array([0, 1., 0])
    k = np.cross(y, -u)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return roll @ (np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K)
