/- Auto-generated Complete Multi-Split ReLU BaB Tree Proof (bab40_07) -/
import CertVerifier.Basic
import CertVerifier.Core

set_option maxHeartbeats 0
set_option maxRecDepth 100000

namespace CertVerifier.Benchmarks.SplitBaBCert
open CertVerifier

def babModel : DyadicMLP := {
    wBits := 12
    layers := [
      { weights := [[-104, -608, -877, 2690], [304, -1316, -1621, -955], [759, 2722, 216, 428], [-1832, -2880, -464, -731], [-385, 1897, -3501, 1099], [791, -1518, -923, 1955], [917, 4589, -917, -5746], [-950, -3175, -1946, 297], [2929, 1232, -2382, 2927], [1605, -1009, 3688, -736], [1103, 2036, 2973, 2058], [1355, 3439, -741, 719], [1514, -797, 970, -1533], [5612, -1341, 2196, 2228], [-1831, 2094, -1466, 1726], [-60, -356, 3318, -3243]], biases := [-772, -2583, -618, 488, 794, 190, -365, 591, -304, -674, -142, -13, -520, -1070, -54, 1415] },
      { weights := [[1168, -1050, 1173, 1329, -391, 1531, 1238, 1040, 567, -919, -824, -1049, -1096, 258, 951, 2987], [420, -275, -9, -70, -2599, 121, -377, 718, -392, -413, 172, -525, 452, 277, 381, 1672], [2022, 9, -353, -1013, -977, -580, -1483, -462, 994, 1343, -2993, 2336, -867, -1823, -18, 1325], [-1483, 12, -1358, -2260, 1522, 36, 1036, -1370, 476, -699, -1989, -90, 577, 769, -327, -679], [-1498, -420, -1036, 767, 1539, -1102, -18, 1161, 507, -79, -830, -2437, -1657, -1047, -575, 353], [-1409, 1463, -513, -998, -1444, -363, 1331, 795, -1523, 176, 855, 959, 2474, -362, -1003, -1780], [1057, 2961, 408, 637, 1227, 1888, -2654, -1164, -397, -1192, -278, 2112, -1325, -438, 1071, 456], [-1449, 476, -1150, -676, 1008, 369, -504, -1166, 73, -1557, 339, 1545, 743, 37, -1317, -879], [-361, 138, -1033, -1020, 195, 695, 1474, 518, 1756, 2296, 1099, 764, 1302, -749, -677, 932], [941, -832, 2247, 1134, -716, 941, -1151, 597, 160, 1299, 1985, 254, 985, 53, -166, 1343], [4362, 209, -268, -79, 1716, 1734, 241, -254, -786, 1127, 745, 2109, -140, 1186, 2526, -1520], [2708, 1219, 1569, -111, -486, 1604, -620, 25, -166, -1627, -1, 1342, 710, 296, -1250, -358], [267, -2084, 237, 400, 1472, 997, -1651, 1431, -1148, 323, 858, 426, 2533, 1533, 261, 676], [-107, -1574, -2190, 159, -294, 1335, 496, -1688, 895, 1454, 480, -1373, -1028, 2881, -1428, 518], [-328, -309, 50, 138, -437, -558, -615, 695, 265, -2260, 659, -842, -1008, 857, 586, -1957], [1384, -10, 260, -2079, 719, -72, 2936, 941, 1212, -179, 1418, -68, -347, -800, 175, 548]], biases := [1050, -1077, 206, 1100, 1427, 171, -270, -1090, 458, -2057, -857, 620, 126, -338, -115, -701] },
      { weights := [[575, 231, 1575, -1072, -966, 1132, -144, 245, 1988, -1050, -640, 218, -605, 23, -3342, 596], [-1047, -113, 17, 1292, 538, 972, -374, 114, 842, 1095, 1079, 474, 2234, -346, -2681, -775]], biases := [1139, -364] }
    ]
  }
def babXLo : List Int := [-134217728, -134217728, -134217728, -134217728]
def babXHi : List Int := [134217728, 134217728, 134217728, 134217728]
def babTargetC : List Int := [1, -1]
def babRhsFloor : Int := 0

def initSp : List (List Int) := initSplits babModel.layers

def sp_0_neg : List (List Int) := setSplitAt initSp 1 10 0
def sp_0_pos : List (List Int) := setSplitAt initSp 1 10 1
def sp_1_neg : List (List Int) := setSplitAt sp_0_neg 1 3 0
def sp_1_pos : List (List Int) := setSplitAt sp_0_neg 1 3 1
def leafCert_0 : SplitBoxCert := {
    infeasible := false,
    infLayer := 0,
    infNeuron := 0,
    B_work := 30,
    B_a := 24,
    B_lam := 16,
    splits := [[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], [-1, -1, -1, 0, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1]],
    lBounds := [[-342589440, -814612480, -297172992, -65634304, -17367040, -120160256, -494436352, -53739520, -390004736, -407306240, -304939008, -208338944, -294060032, -653295616, -247365632, 142311424], [221820984, -586127144, -479773264, -253071344, 95221304, -613959440, -425132064, -699190544, 19300176, -662415840, -520883976, -93591400, -130280696, -400873568, -514775520, -357309992]],
    uBounds := [[-62160896, -539623424, -26836992, 321486848, 433651712, 219774976, 303071232, 363593728, 230621184, 53936128, 230490112, 201523200, 21430272, 92307456, 219054080, 599556096], [1171453152, 71301384, 436531864, 0, 780493296, 262593112, 438360384, -85837288, 704813720, 6501464, 0, 314786128, 634993608, 269503608, 77040976, 430737416]],
    kappas := [[0, 0, 0, 65536, 65536, 65536, 0, 65536, 65536, 0, 0, 65536, 0, 0, 65536, 65536], [65536, 0, 0, 65536, 65536, 0, 65536, 0, 65536, 0, 0, 65536, 65536, 0, 0, 0]],
    betas := [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1660701, 0, 0, 0, 0, 0]],
    A_lo := [4613667, 4084460, 3204111, 2081503],
    d_lo := 3270589496922040,
    lb_int := 1393723550961592
  }
theorem leafCert_0_ok : checkSplitBoxCert babModel babXLo babXHi babTargetC babRhsFloor sp_1_neg leafCert_0 = true := by decide

def leafCert_1 : SplitBoxCert := {
    infeasible := false,
    infLayer := 0,
    infNeuron := 0,
    B_work := 30,
    B_a := 24,
    B_lam := 16,
    splits := [[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], [-1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1]],
    lBounds := [[-342589440, -814612480, -297172992, -65634304, -17367040, -120160256, -494436352, -53739520, -390004736, -407306240, -304939008, -208338944, -294060032, -653295616, -247365632, 142311424], [221820984, -586127144, -479773264, 0, 95221304, -613959440, -425132064, -699190544, 19300176, -662415840, -520883976, -93591400, -130280696, -400873568, -514775520, -357309992]],
    uBounds := [[-62160896, -539623424, -26836992, 321486848, 433651712, 219774976, 303071232, 363593728, 230621184, 53936128, 230490112, 201523200, 21430272, 92307456, 219054080, 599556096], [1171453152, 71301384, 436531864, 551641488, 780493296, 262593112, 438360384, -85837288, 704813720, 6501464, 0, 314786128, 634993608, 269503608, 77040976, 430737416]],
    kappas := [[0, 0, 0, 65536, 65536, 65536, 0, 65536, 65536, 0, 0, 65536, 0, 0, 65536, 65536], [65536, 0, 0, 65536, 65536, 0, 65536, 0, 65536, 0, 0, 65536, 65536, 0, 0, 0]],
    betas := [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1660701, 0, 0, 0, 0, 0]],
    A_lo := [591170, -2970305, 5972410, -1251858],
    d_lo := 1656051674943416,
    lb_int := 208413754691512
  }
theorem leafCert_1_ok : checkSplitBoxCert babModel babXLo babXHi babTargetC babRhsFloor sp_1_pos leafCert_1 = true := by decide

def splitSub_1 : SplitBaBTree := (SplitBaBTree.splitNeuron 1 3 (SplitBaBTree.leaf leafCert_0) (SplitBaBTree.leaf leafCert_1))
theorem splitSub_1_ok : checkSplitBaBTree babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_0_neg splitSub_1 = true :=
  checkSplitBaBTree_split_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_0_neg 1 3 (SplitBaBTree.leaf leafCert_0) (SplitBaBTree.leaf leafCert_1) (checkSplitBaBTree_leaf_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_1_neg leafCert_0 (by decide) leafCert_0_ok) (checkSplitBaBTree_leaf_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_1_pos leafCert_1 (by decide) leafCert_1_ok)

def sp_2_neg : List (List Int) := setSplitAt sp_0_pos 1 3 0
def sp_2_pos : List (List Int) := setSplitAt sp_0_pos 1 3 1
def leafCert_2 : SplitBoxCert := {
    infeasible := false,
    infLayer := 0,
    infNeuron := 0,
    B_work := 30,
    B_a := 24,
    B_lam := 16,
    splits := [[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], [-1, -1, -1, 0, -1, -1, -1, -1, -1, -1, 1, -1, -1, -1, -1, -1]],
    lBounds := [[-342589440, -814612480, -297172992, -65634304, -17367040, -120160256, -494436352, -53739520, -390004736, -407306240, -304939008, -208338944, -294060032, -653295616, -247365632, 142311424], [221820984, -586127144, -479773264, -253071344, 95221304, -613959440, -425132064, -699190544, 19300176, -662415840, 0, -93591400, -130280696, -400873568, -514775520, -357309992]],
    uBounds := [[-62160896, -539623424, -26836992, 321486848, 433651712, 219774976, 303071232, 363593728, 230621184, 53936128, 230490112, 201523200, 21430272, 92307456, 219054080, 599556096], [1171453152, 71301384, 436531864, 0, 780493296, 262593112, 438360384, -85837288, 704813720, 6501464, 337423592, 314786128, 634993608, 269503608, 77040976, 430737416]],
    kappas := [[0, 0, 0, 65536, 65536, 65536, 0, 65536, 0, 0, 0, 65536, 0, 0, 65536, 65536], [65536, 0, 0, 65536, 65536, 0, 65536, 0, 65536, 0, 0, 65536, 65536, 0, 0, 0]],
    betas := [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 32934924, 0, 0, 0, 0, 0, 0, 8561651, 0, 0, 0, 0, 0]],
    A_lo := [7454294, 11117792, 6580104, -9551700],
    d_lo := 9040140990696280,
    lb_int := 4382263722134360
  }
theorem leafCert_2_ok : checkSplitBoxCert babModel babXLo babXHi babTargetC babRhsFloor sp_2_neg leafCert_2 = true := by decide

def sp_3_neg : List (List Int) := setSplitAt sp_2_pos 0 13 0
def sp_3_pos : List (List Int) := setSplitAt sp_2_pos 0 13 1
def sp_4_neg : List (List Int) := setSplitAt sp_3_neg 1 12 0
def sp_4_pos : List (List Int) := setSplitAt sp_3_neg 1 12 1
def leafCert_3 : SplitBoxCert := {
    infeasible := false,
    infLayer := 0,
    infNeuron := 0,
    B_work := 30,
    B_a := 24,
    B_lam := 16,
    splits := [[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1], [-1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 0, -1, -1, -1]],
    lBounds := [[-342589440, -814612480, -297172992, -65634304, -17367040, -120160256, -494436352, -53739520, -390004736, -407306240, -304939008, -208338944, -294060032, -653295616, -247365632, 142311424], [221820984, -586127144, -438690136, 0, 118816496, -605801408, -415261296, -699190544, 36179640, -662415840, 0, -93591400, -130280696, -400873568, -514775520, -339281192]],
    uBounds := [[-62160896, -539623424, -26836992, 321486848, 433651712, 219774976, 303071232, 363593728, 230621184, 53936128, 230490112, 201523200, 21430272, 0, 219054080, 599556096], [1165638864, 65058912, 436531864, 534311304, 780493296, 262593112, 438360384, -86671120, 704813720, 5307056, 310695896, 308115472, 0, 204577392, 57727624, 430737416]],
    kappas := [[0, 0, 0, 65536, 65536, 65536, 0, 65536, 65536, 0, 0, 65536, 0, 0, 65536, 65536], [65536, 0, 32771, 65536, 65536, 0, 65536, 0, 65536, 0, 0, 65536, 65536, 0, 0, 0]],
    betas := [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
    A_lo := [1074335, -10276096, 12432196, -8390182],
    d_lo := 7905000822673109,
    lb_int := 3586839495315157
  }
theorem leafCert_3_ok : checkSplitBoxCert babModel babXLo babXHi babTargetC babRhsFloor sp_4_neg leafCert_3 = true := by decide

def leafCert_4 : SplitBoxCert := {
    infeasible := false,
    infLayer := 0,
    infNeuron := 0,
    B_work := 30,
    B_a := 24,
    B_lam := 16,
    splits := [[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1], [-1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, -1, -1]],
    lBounds := [[-342589440, -814612480, -297172992, -65634304, -17367040, -120160256, -494436352, -53739520, -390004736, -407306240, -304939008, -208338944, -294060032, -653295616, -247365632, 142311424], [221820984, -586127144, -438690136, 0, 118816496, -605801408, -415261296, -699190544, 36179640, -662415840, 0, -93591400, 0, -400873568, -514775520, -339281192]],
    uBounds := [[-62160896, -539623424, -26836992, 321486848, 433651712, 219774976, 303071232, 363593728, 230621184, 53936128, 230490112, 201523200, 21430272, 0, 219054080, 599556096], [1165638864, 65058912, 436531864, 534311304, 780493296, 262593112, 438360384, -86671120, 704813720, 5307056, 310695896, 308115472, 600445920, 204577392, 57727624, 430737416]],
    kappas := [[0, 0, 0, 65536, 65536, 65536, 0, 65536, 65536, 0, 0, 65536, 0, 0, 65536, 65536], [65536, 0, 27502, 65536, 65536, 0, 65536, 0, 65536, 0, 0, 65536, 65536, 0, 0, 0]],
    betas := [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
    A_lo := [4170005, -7365528, 14988046, -7381160],
    d_lo := 4576480028961842,
    lb_int := 25862991948850
  }
theorem leafCert_4_ok : checkSplitBoxCert babModel babXLo babXHi babTargetC babRhsFloor sp_4_pos leafCert_4 = true := by decide

def splitSub_4 : SplitBaBTree := (SplitBaBTree.splitNeuron 1 12 (SplitBaBTree.leaf leafCert_3) (SplitBaBTree.leaf leafCert_4))
theorem splitSub_4_ok : checkSplitBaBTree babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_3_neg splitSub_4 = true :=
  checkSplitBaBTree_split_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_3_neg 1 12 (SplitBaBTree.leaf leafCert_3) (SplitBaBTree.leaf leafCert_4) (checkSplitBaBTree_leaf_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_4_neg leafCert_3 (by decide) leafCert_3_ok) (checkSplitBaBTree_leaf_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_4_pos leafCert_4 (by decide) leafCert_4_ok)

def leafCert_5 : SplitBoxCert := {
    infeasible := false,
    infLayer := 0,
    infNeuron := 0,
    B_work := 30,
    B_a := 24,
    B_lam := 16,
    splits := [[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, -1, -1], [-1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, -1, -1, -1, -1, -1]],
    lBounds := [[-342589440, -814612480, -297172992, -65634304, -17367040, -120160256, -494436352, -53739520, -390004736, -407306240, -304939008, -208338944, -294060032, 0, -247365632, 142311424], [221820984, -586127144, -479773264, 0, 95221304, -613959440, -425132064, -699190544, 19300176, -662415840, 0, -93591400, -130280696, -400873568, -514775520, -357309992]],
    uBounds := [[-62160896, -539623424, -26836992, 321486848, 433651712, 219774976, 303071232, 363593728, 230621184, 53936128, 230490112, 201523200, 21430272, 92307456, 219054080, 599556096], [1171453152, 71301384, 436531864, 551641488, 780493296, 262593112, 438360384, -85837288, 704813720, 6501464, 337423592, 314786128, 634993608, 269503608, 77040976, 430737416]],
    kappas := [[0, 0, 0, 65536, 65536, 65536, 0, 65536, 65536, 0, 65536, 38815, 0, 0, 65536, 65536], [65536, 0, 64024, 65536, 65536, 0, 65536, 0, 65536, 0, 0, 65536, 65536, 0, 0, 8378]],
    betas := [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 33440856, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17229442, 0, 0, 0, 0, 0]],
    A_lo := [-58674641, 414121, 510796, -44649781],
    d_lo := 18713446307680013,
    lb_int := 4721336881598221
  }
theorem leafCert_5_ok : checkSplitBoxCert babModel babXLo babXHi babTargetC babRhsFloor sp_3_pos leafCert_5 = true := by decide

def splitSub_3 : SplitBaBTree := (SplitBaBTree.splitNeuron 0 13 splitSub_4 (SplitBaBTree.leaf leafCert_5))
theorem splitSub_3_ok : checkSplitBaBTree babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_2_pos splitSub_3 = true :=
  checkSplitBaBTree_split_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_2_pos 0 13 splitSub_4 (SplitBaBTree.leaf leafCert_5) splitSub_4_ok (checkSplitBaBTree_leaf_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_3_pos leafCert_5 (by decide) leafCert_5_ok)

def splitSub_2 : SplitBaBTree := (SplitBaBTree.splitNeuron 1 3 (SplitBaBTree.leaf leafCert_2) splitSub_3)
theorem splitSub_2_ok : checkSplitBaBTree babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_0_pos splitSub_2 = true :=
  checkSplitBaBTree_split_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_0_pos 1 3 (SplitBaBTree.leaf leafCert_2) splitSub_3 (checkSplitBaBTree_leaf_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 sp_2_neg leafCert_2 (by decide) leafCert_2_ok) splitSub_3_ok

def splitSub_0 : SplitBaBTree := (SplitBaBTree.splitNeuron 1 10 splitSub_1 splitSub_2)
theorem splitSub_0_ok : checkSplitBaBTree babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 initSp splitSub_0 = true :=
  checkSplitBaBTree_split_ok babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 initSp 1 10 splitSub_1 splitSub_2 splitSub_1_ok splitSub_2_ok

theorem babShape_ok : allTrue (fun lay => lay.weights.length == lay.biases.length) babModel.layers = true := by decide

theorem exp_v3_split_bab_sound (x : List Frac)
    (hx : inBoxList x babXLo babXHi (pow2Int 30) (pow2Int_pos 30)) :
    Frac.zero < dotIntFrac babTargetC (evalMLPQ babModel x) +
      Frac.ofDyadic babRhsFloor (pow2Int (24 + 30)) (pow2Int_pos _) :=
  theorem_split_bab_tree_sound babModel babXLo babXHi babTargetC babRhsFloor 30 24 16 splitSub_0
    babShape_ok splitSub_0_ok x hx

#print axioms exp_v3_split_bab_sound
end CertVerifier.Benchmarks.SplitBaBCert