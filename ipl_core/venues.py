"""The 14 IPL grounds (spec 4.4). model_venue is the string the model sees (parity with the Streamlit app)."""
from dataclasses import dataclass

from .constants import HOME_GROUNDS
from .features import is_home


@dataclass(frozen=True)
class VenueInfo:
    key: str
    label: str
    city: str
    home_team: str | None
    model_venue: str
    history_names: tuple[str, ...]
    has_3d: bool = True


_VIZAG = "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam"
_MULLANPUR = "Maharaja Yadavindra Singh International Cricket Stadium, "

# key, label, city, model_venue, history_names
_ROWS = [
    ("wankhede", "Wankhede Stadium", "Mumbai", "Wankhede Stadium", ("Wankhede Stadium, Mumbai",)),
    ("chepauk", "MA Chidambaram Stadium", "Chennai", "MA Chidambaram Stadium",
     ("MA Chidambaram Stadium, Chepauk, Chennai", "MA Chidambaram Stadium, Chennai")),
    ("chinnaswamy", "M Chinnaswamy Stadium", "Bengaluru", "M Chinnaswamy Stadium",
     ("M Chinnaswamy Stadium, Bengaluru", "M.Chinnaswamy Stadium, Bengaluru")),
    ("eden", "Eden Gardens", "Kolkata", "Eden Gardens", ("Eden Gardens, Kolkata",)),
    ("kotla", "Arun Jaitley Stadium", "Delhi", "Arun Jaitley Stadium", ("Arun Jaitley Stadium, Delhi",)),
    ("uppal", "Rajiv Gandhi International Stadium", "Hyderabad", "Rajiv Gandhi International Stadium",
     ("Rajiv Gandhi International Stadium, Uppal, Hyderabad", "Rajiv Gandhi International Stadium, Hyderabad")),
    ("sms", "Sawai Mansingh Stadium", "Jaipur", "Sawai Mansingh Stadium", ("Sawai Mansingh Stadium, Jaipur",)),
    ("mullanpur", "Maharaja Yadavindra Singh Stadium", "Mullanpur", "Maharaja Yadavindra Singh Stadium",
     (_MULLANPUR + "Mullanpur", _MULLANPUR + "New Chandigarh", _MULLANPUR + "Mullanpur, New Chandigarh")),
    ("ekana", "Ekana Cricket Stadium", "Lucknow", "BRSABV Ekana Cricket Stadium",
     ("Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",)),
    ("motera", "Narendra Modi Stadium", "Ahmedabad", "Narendra Modi Stadium", ("Narendra Modi Stadium, Ahmedabad",)),
    ("dharamsala", "HPCA Stadium", "Dharamsala", "HPCA Cricket Stadium",
     ("Himachal Pradesh Cricket Association Stadium, Dharamsala",)),
    ("guwahati", "Barsapara Stadium", "Guwahati", "ACA Cricket Stadium", ("Barsapara Cricket Stadium, Guwahati",)),
    ("vizag", "ACA-VDCA Stadium", "Visakhapatnam", _VIZAG, (_VIZAG,)),
    ("raipur", "Shaheed Veer Narayan Singh Stadium", "Raipur",
     "Shaheed Veer Narayan Singh International Cricket Stadium",
     ("Shaheed Veer Narayan Singh International Stadium, Raipur",)),
]


def _home_team(model_venue: str) -> str | None:
    # Same rule the model uses, so the UI label never disagrees with the home flag.
    return next((c for c in HOME_GROUNDS if is_home(c, model_venue)), None)


VENUE_TABLE: dict[str, VenueInfo] = {
    k: VenueInfo(k, label, city, _home_team(mv), mv, hist) for k, label, city, mv, hist in _ROWS
}
