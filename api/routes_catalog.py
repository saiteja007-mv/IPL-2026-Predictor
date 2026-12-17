from fastapi import APIRouter, Depends

from ipl_core.artifacts import Bundle
from ipl_core.venues import VENUE_TABLE

from .cards import squads_payload
from .deps import get_bundle
from .schemas import SquadsOut, VenueOut

router = APIRouter()


@router.get("/venues", response_model=list[VenueOut])
def venues():
    return [
        VenueOut(key=v.key, label=v.label, city=v.city, home_team=v.home_team, has_3d=v.has_3d,
                 data_url=f"/venues/{v.key}.json")
        for v in VENUE_TABLE.values()
    ]


@router.get("/squads", response_model=SquadsOut)
def squads(bundle: Bundle = Depends(get_bundle)):
    return squads_payload(bundle)
