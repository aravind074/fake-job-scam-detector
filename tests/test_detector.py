import sys; sys.path.insert(0,"src")
from detector import explain
def test_fee_signal():
    risks,_=explain("Pay registration fee, WhatsApp only, urgent hiring")
    assert "upfront_fee" in risks and "whatsapp_only" in risks
def test_legit_signal():
    _,legit=explain("Interview process technical round, no fee, responsibilities SQL")
    assert "official_process" in legit
