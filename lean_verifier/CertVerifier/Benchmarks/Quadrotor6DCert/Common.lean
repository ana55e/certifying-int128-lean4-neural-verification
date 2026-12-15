/- Auto-generated Common defs for CertVerifier.Benchmarks.Quadrotor6DCert -/
import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Lyapunov

namespace CertVerifier.Benchmarks.Quadrotor6DCert
open CertVerifier

def modelV : DyadicMLP := {
    wBits := 11
    layers := [
      { weights := [[2048, 0, 0, 0, 0, 0], [0, 2048, 0, 0, 0, 0], [0, 0, 2048, 0, 0, 0], [0, 0, 0, 2048, 0, 0], [0, 0, 0, 0, 2048, 0], [0, 0, 0, 0, 0, 2048], [-2048, 0, 0, 0, 0, 0], [0, -2048, 0, 0, 0, 0], [0, 0, -2048, 0, 0, 0], [0, 0, 0, -2048, 0, 0], [0, 0, 0, 0, -2048, 0], [0, 0, 0, 0, 0, -2048], [614, -410, 819, 205, -410, 614], [-410, 614, -205, 819, 410, -614]], biases := [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1126, -1126] },
      { weights := [[2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 41, 41]], biases := [0] }
    ]
  }

def modelCtrl : DyadicMLP := {
    wBits := 16
    layers := [
      { weights := [[0, 2416, 0, 0, -5900, 0], [366, 0, -149, -48, 0, 14], [0, 26214, 0, 0, 26214, 0], [0, -26214, 0, 0, -26214, 0]], biases := [524288, 524288, -36045, -36045] },
      { weights := [[65536, 0, 262, -262], [0, 65536, 0, 0], [65536, 0, 262, -262], [0, 65536, 0, 0]], biases := [-518134, -523682, -530442, -524894] },
      { weights := [[65536, 0, -65536, 0], [0, 65536, 0, -65536]], biases := [-6154, -606] }
    ]
  }
def optCtrl : Option DyadicMLP := some modelCtrl
def plantProg : PlantProgram := {
    ops := [
      PlantOp.state 0,
      PlantOp.state 1,
      PlantOp.state 2,
      PlantOp.state 3,
      PlantOp.state 4,
      PlantOp.state 5,
      PlantOp.linComb (65536) [(-32, 0), (79, 2), (247, 3), (-853, 5)] (0),
      PlantOp.linComb (65536) [(1311, 1), (-910, 4)] (0),
      PlantOp.linComb (32768) [(123, 0), (-123, 2), (-123, 3), (123, 5)] (0),
      PlantOp.linComb (65536) [(279, 0), (-436, 2), (-772, 3), (1434, 5)] (0),
      PlantOp.linComb (65536) [(-2517, 1), (3277, 4)] (0),
      PlantOp.linComb (65536) [(-2123, 0), (1357, 2), (767, 3), (-413, 5)] (0),
      PlantOp.ctrl 0,
      PlantOp.ctrl 1,
      PlantOp.linComb (5) [(10, 12)] (49),
      PlantOp.sinStep 8,
      PlantOp.cosStep 8,
      PlantOp.mulStep 14 15,
      PlantOp.mulStep 14 16,
      PlantOp.linComb (12) [(12, 6), (1, 9)] (0),
      PlantOp.linComb (12) [(12, 7), (1, 10)] (0),
      PlantOp.linComb (12) [(12, 8), (1, 11)] (0),
      PlantOp.linComb (12) [(12, 9), (-1, 17)] (0),
      PlantOp.linComb (60) [(60, 10), (5, 18)] (-49),
      PlantOp.linComb (6) [(6, 11), (25, 13)] (0),
      PlantOp.linComb (565009971) [(273704779776, 19), (-957993795584, 21), (300338085888, 22), (-93103718400, 24)] (0),
      PlantOp.linComb (2005677) [(214761472, 20), (59637760, 23)] (0),
      PlantOp.linComb (565009971) [(728657510400, 19), (-2117572599808, 21), (751304687616, 22), (-157619355648, 24)] (0),
      PlantOp.linComb (565009971) [(-620953436160, 19), (1194872504320, 21), (-552693497856, 22), (75180244992, 24)] (0),
      PlantOp.linComb (668559) [(54984704, 20), (28639232, 23)] (0),
      PlantOp.linComb (565009971) [(-166000705536, 19), (185816031232, 21), (-101726896128, 22), (10664607744, 24)] (0)
    ],
    outRegs := [25, 26, 27, 28, 29, 30]
  }
def cV : List Int := [1]
def domLo : List Int := [-1048576, -1048576, -1048576, -1048576, -1048576, -1048576]
def domHi : List Int := [1048576, 1048576, 1048576, 1048576, 1048576, 1048576]

def eqLo : List Int := [-262144, -262144, -262144, -262144, -262144, -262144]
def eqHi : List Int := [262144, 262144, 262144, 262144, 262144, 262144]
def eqDomLo : List Int := [-262144, -262144, -262144, -262144, -262144, -262144]
def eqDomHi : List Int := [262144, 262144, 262144, 262144, 262144, 262144]
def eqRhoInt : Int := 137438953472

end CertVerifier.Benchmarks.Quadrotor6DCert