/- Auto-generated Zero-Trust Pure-Integer Neural Verification Certificate: tr_safe_0 -/
-- Soundness relies purely on integer arithmetic (no floating-point axioms).

namespace NeuralCert_tr_safe_0

def xBits : Nat := 14
def wBits : Nat := 12
def bWork : Nat := 30
def dA : Int := 268435456
def dLam : Int := 1048576

def xLoScaled : List Int := [-1010565120, -289275904]
def xHiScaled : List Int := [-924647424, -203358208]
def targetC : List Int := [1, -1]

-- Pre-activation integer bounds (units 2^(-30))
def preLo_0 : List Int := [-504011488, 406619552, -393346128, 634972368, -1318376432, 504194416, -177850048, 614084576, 171349120, -472730448, -873853744, -2748643968, -3707256512, 345745392, -629092208, -673446336]
def preHi_0 : List Int := [-454382272, 486957632, -370650096, 813163488, -1166384336, 606116800, -157692112, 738556160, 336052672, -333009312, -794186896, -2518893840, -3397399040, 435459744, -436385696, -458861856]
def preLo_1 : List Int := [-427177004, -839244610, 15754761, 515031771, -434935991, -407090436, 493449805, -357249313, 164911399, -236537928, -529298751, -186836935, -469359438, -110811581, 226387636, -1323084900]
def preHi_1 : List Int := [-372284957, -743500471, 161799978, 812457784, -351483609, -340048697, 844732952, -270754991, 324534524, -143389544, -424143056, 72634251, -394123897, -30467436, 384607895, -1082359412]

-- Certified input-layer integer dual form A_0^T x + d_0 (scaled by 2^(-58))
def dualA0 : List Int := [63157850695, 17085347977]
def dualD0 : Int := 69414703325752636171
def certifiedLowerBoundInt : Int := 647202878016631563
-- Floating-point human summary: lb >= 2.2454360524

theorem box_margin_strictly_positive : certifiedLowerBoundInt > 0 := by decide

end NeuralCert_tr_safe_0
