/- Auto-generated Common defs for CertVerifier.Benchmarks.CartPole4DCert -/
import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Lyapunov

namespace CertVerifier.Benchmarks.CartPole4DCert
open CertVerifier

def modelV : DyadicMLP := {
    wBits := 11
    layers := [
      { weights := [[2029, 37, 280, -50], [-101, 1769, -468, 37], [71, 139, 2037, -42], [-99, 156, 320, 1573], [-1889, 61, 325, -97], [14, -1840, -174, 16], [104, 145, -1862, -49], [-81, 83, -59, -1976], [-239, -1168, -415, 105], [-85, 86, -596, 1856]], biases := [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
      { weights := [[2072, 1902, 1993, 1540, 1964, 1816, 1870, 1949, 1068, 926]], biases := [0] }
    ]
  }

def modelCtrl : DyadicMLP := {
    wBits := 14
    layers := [
      { weights := [[-3924, -13356, 22060, 13356], [4915, 3277, 6554, 1638], [-3277, 4915, -4915, 3277]], biases := [98304, -7373, -7373] },
      { weights := [[16384, 655, -655], [16384, 655, -655]], biases := [-87654, -108954] },
      { weights := [[16384, -16384]], biases := [-10650] }
    ]
  }
def optCtrl : Option DyadicMLP := some modelCtrl
def plantProg : PlantProgram := {
    ops := [
      PlantOp.state 0,
      PlantOp.state 1,
      PlantOp.state 2,
      PlantOp.state 3,
      PlantOp.linComb (65536) [(4857, 0), (-3323, 1), (-556, 2), (265, 3)] (0),
      PlantOp.linComb (65536) [(-3323, 0), (14850, 1), (-1917, 2), (-5175, 3)] (0),
      PlantOp.linComb (65536) [(-556, 0), (-1917, 1), (3226, 2), (-6889, 3)] (0),
      PlantOp.linComb (65536) [(265, 0), (-5175, 1), (-6889, 2), (38633, 3)] (0),
      PlantOp.ctrl 0,
      PlantOp.sinStep 6,
      PlantOp.cosStep 6,
      PlantOp.mulStep 7 7,
      PlantOp.mulStep 11 9,
      PlantOp.linComb (20) [(20, 8), (1, 12)] (0),
      PlantOp.mulStep 9 9,
      PlantOp.linComb (20) [(1, 14)] (10),
      PlantOp.invStep 15,
      PlantOp.mulStep 10 13,
      PlantOp.linComb (50) [(539, 9), (-50, 17)] (0),
      PlantOp.mulStep 18 16,
      PlantOp.mulStep 19 10,
      PlantOp.linComb (220) [(200, 13), (-10, 20)] (0),
      PlantOp.linComb (12) [(12, 4), (1, 5)] (0),
      PlantOp.linComb (12) [(12, 5), (1, 21)] (0),
      PlantOp.linComb (12) [(12, 6), (1, 7)] (0),
      PlantOp.linComb (12) [(12, 7), (1, 19)] (0),
      PlantOp.linComb (2449071045458327) [(51180319992250368, 22), (20284490374971392, 23), (41871919467921408, 24), (9832658766004224, 25)] (0),
      PlantOp.linComb (2449071045458327) [(20284490374971392, 22), (23899916218597376, 23), (39143079102119936, 24), (10042278580912128, 25)] (0),
      PlantOp.linComb (2449071045458327) [(41871919467921408, 22), (39143079102119936, 23), (146660436735950848, 24), (31108459720146944, 25)] (0),
      PlantOp.linComb (2449071045458327) [(9832658766004224, 22), (10042278580912128, 23), (31108459720146944, 24), (10979515857698816, 25)] (0)
    ],
    outRegs := [26, 27, 28, 29]
  }
def cV : List Int := [1]
def domLo : List Int := [-1048576, -1048576, -1048576, -1048576]
def domHi : List Int := [1048576, 1048576, 1048576, 1048576]

def eqLo : List Int := [-262144, -262144, -262144, -262144]
def eqHi : List Int := [262144, 262144, 262144, 262144]
def eqDomLo : List Int := [-1048576, -1048576, -1048576, -1048576]
def eqDomHi : List Int := [1048576, 1048576, 1048576, 1048576]
def eqRhoInt : Int := 55357072160

end CertVerifier.Benchmarks.CartPole4DCert