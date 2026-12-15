/- Auto-generated Common defs for CertVerifier.Benchmarks.PathTrackingCert -/
import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Lyapunov

namespace CertVerifier.Benchmarks.PathTrackingCert
open CertVerifier

def modelV : DyadicMLP := {
    wBits := 11
    layers := [
      { weights := [[-2117, 1260], [2862, 618], [-557, 1685], [-2524, -791], [2072, 280], [1300, -1405], [-2113, 432], [2358, 39], [897, 1847], [1860, 272], [-2789, -1809], [-2344, 859]], biases := [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
      { weights := [[147, -322, -59, -394, 173, 122, -312, -450, -312, 299, -477, 145], [997, 1179, 76, 2123, 940, 1153, 1158, 1719, 797, 1213, 1944, 293], [233, -315, -54, 91, -667, -126, -519, -682, -464, -361, -85, 185], [164, -72, -436, -235, -685, -98, 142, -353, -609, -473, -65, -88], [-721, -65, -412, -356, 111, -103, 175, -169, 35, 115, 21, 282], [375, 1176, 958, 1659, 1871, 335, 947, 1326, 715, 1177, 1886, 884], [-259, 259, 24, -45, 56, -458, 25, -514, -519, 299, -220, 98], [-303, -322, -376, 310, 29, -200, -391, 244, 274, -127, -628, -615], [1053, 1175, 211, 1589, 1797, 714, 675, 1389, 1073, 1830, 1474, 892], [-240, 761, 848, 2423, 1653, 575, 1101, 1662, -18, 1101, 889, 173], [-759, -219, -213, -151, 191, -206, -46, 203, -123, -329, -802, -352], [-33, -1433, -2590, -299, -226, 1051, -314, -50, -296, -671, 10, 507]], biases := [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
      { weights := [[-152, 954, -282, -19, -144, 1251, -52, -105, 1285, 1209, -108, -366]], biases := [0] }
    ]
  }

def modelCtrl : DyadicMLP := {
    wBits := 11
    layers := [
      { weights := [[2413, 2782], [1967, 1276], [-2235, -1325], [-1930, -2366], [2176, 2676], [-1029, -196], [-2160, -2389], [2025, 826]], biases := [0, 0, 0, 0, 0, 0, 0, 0] },
      { weights := [[-1306, -2294, 2744, 2328, -2041, 901, 1597, -1286], [-1306, -2294, 2744, 2328, -2041, 901, 1597, -1286]], biases := [2355, -2355] },
      { weights := [[2048, -2048]], biases := [-2355] }
    ]
  }
def optCtrl : Option DyadicMLP := some modelCtrl
def plantProg : PlantProgram := {
    ops := [
      PlantOp.state 0,
      PlantOp.state 1,
      PlantOp.ctrl 0,
      PlantOp.sinStep 1,
      PlantOp.cosStep 1,
      PlantOp.linComb (1) [(-1, 0)] (4),
      PlantOp.invStep 5,
      PlantOp.mulStep 4 6,
      PlantOp.linComb (16) [(16, 0), (1, 3)] (0),
      PlantOp.linComb (64) [(64, 1), (4, 2), (-4, 7)] (1)
    ],
    outRegs := [8, 9]
  }
def cV : List Int := [1]
def eqLo : List Int := [-10486, -10486]
def eqHi : List Int := [10486, 10486]
def domLo : List Int := [-196608, -196608]
def domHi : List Int := [196608, 196608]
def rhoInt : Int := 6200652816

end CertVerifier.Benchmarks.PathTrackingCert