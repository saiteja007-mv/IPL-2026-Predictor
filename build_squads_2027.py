"""Build Datasets/ipl_2027_squads.json from the IPL 2027 mini-auction (Goa, 2026-12-16).

Sources (fetched 2026-12-16):
  - Cricinfo "How the squads stack up after the IPL 2027 auction" (roles, full squads)
  - Cricbuzz "IPL 2027 Auction: Complete Squads" (retained + bought, prices)
  - Sportstar sold/unsold list (prices; settles Shahrukh Khan = 1.6 cr, adds JJ Basson)
Conflicts resolved: Cricbuzz lists Marco Jansen as PBKS-retained (would be 26; Cricinfo says he left).
Cricinfo omits JJ Basson from RR's full squad and prices Shahrukh Khan at 30 lakh; Sportstar/Cricbuzz win.

Run: python build_squads_2027.py   (re-run after any trade/replacement edit below)
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "Datasets" / "ipl_2027_squads.json"
PREV = json.loads((ROOT / "Datasets" / "ipl_2026_squads.json").read_text(encoding="utf-8"))

# role codes: BAT batter, WK keeper, AR allrounder, SPIN spinner, PACE fast bowler. * = overseas
# price in INR crore for auction buys; retained/traded players have no price.
TEAMS = {
    "RCB": dict(captain="Rajat Patidar", players="""
        BAT Virat Kohli | BAT Rajat Patidar | BAT Tim David* | BAT Devdutt Padikkal | BAT Shahrukh Khan=1.6
        WK Phil Salt* | WK Jitesh Sharma | WK Jordan Cox*
        AR Venkatesh Iyer | AR Krunal Pandya | AR Tom Curran*=2 | AR Romario Shepherd* | AR Kanishk Chouhan | AR Manvanth Kumar=0.3
        SPIN Suyash Sharma | SPIN Badal Rawat=0.3 | SPIN Vicky Ostwal
        PACE Josh Hazlewood* | PACE Bhuvneshwar Kumar | PACE Rasikh Salam | PACE Yash Dayal | PACE Jacob Duffy* | PACE Nuwan Thushara* | PACE Pratyush Kumar=0.3 | PACE Abhinandan Singh"""),
    "RR": dict(captain="Riyan Parag", players="""
        BAT Yashasvi Jaiswal | BAT Vaibhav Sooryavanshi | BAT Shubham Dubey | BAT Aman Rao | BAT Lhuan-dre Pretorius* | BAT Kodimela Himateja=0.3 | BAT Pukhraj Mann=0.3
        WK Dhruv Jurel | WK Donovan Ferreira*
        AR Riyan Parag | AR Ravindra Jadeja | AR Dasun Shanaka* | AR Vikalp Tiwari=2.6 | AR James Coles*=7.2
        SPIN Ravi Bishnoi | SPIN M Siddharth | SPIN Yash Raj Punja
        PACE Jofra Archer* | PACE Mohammed Shami | PACE Sandeep Sharma | PACE Nandre Burger* | PACE Sushant Mishra | PACE Brijesh Sharma | PACE Nahid Rana*=15 | PACE JJ Basson*=0.3"""),
    "KKR": dict(captain=None, players="""
        BAT Rinku Singh | BAT Rovman Powell* | BAT Manish Pandey
        WK Angkrish Raghuvanshi | WK Finn Allen* | WK Tim Seifert* | WK Rahul Tripathi=0.75
        AR Ben Stokes*=14 | AR Cameron Green* | AR Dan Lawrence*=9 | AR Sunil Narine* | AR Ramandeep Singh | AR Anukul Roy | AR Sarthak Ranjan | AR Sairaj Patil=0.3 | AR Yudhvir Singh=0.3 | AR Nehal Wadhera=6
        SPIN Varun Chakravarthy | SPIN Prashant Solanki
        PACE Harshit Rana | PACE Vaibhav Arora | PACE Shamar Joseph*=0.75 | PACE Kartik Tyagi | PACE Saurabh Dubey | PACE Onkar Tarmale=0.3"""),
    "DC": dict(captain="KL Rahul", players="""
        BAT Tristan Stubbs* | BAT Paul Walter*=5.2 | BAT Ashutosh Sharma | BAT David Miller* | BAT Sameer Rizvi | BAT Prithvi Shaw | BAT Ashwin Hebbar=0.3 | BAT Sahil Parakh=0.3
        WK Rishabh Pant | WK KL Rahul
        AR Axar Patel | AR Auqib Nabi | AR Vipraj Nigam | AR Madhav Tiwari | AR Aryaman Singh=0.3
        SPIN Zeeshan Ansari | SPIN Tripurana Vijay
        PACE Sonny Baker*=24 | PACE Mukesh Kumar | PACE Mahli Beardman*=4.4 | PACE Kyle Jamieson* | PACE Lungi Ngidi* | PACE Jaydev Unadkat=1 | PACE Sukhdeep Singh Bajwa=1 | PACE Vivek Shelar=0.3"""),
    "MI": dict(captain="Rohit Sharma", players="""
        BAT Rohit Sharma | BAT Suryakumar Yadav | BAT Sherfane Rutherford* | BAT Rahul Kumar=0.3
        WK Ryan Rickelton* | WK Quinton de Kock* | WK SDNV Prasad=0.3
        AR Tilak Varma | AR Naman Dhir | AR Will Jacks* | AR Mitchell Santner* | AR Shardul Thakur | AR Corbin Bosch* | AR Raj Bawa | AR Kartik Yadav=0.3 | AR Divyansh Joshi=0.3
        SPIN Raghu Sharma | SPIN Jhathavedh Subramanyan=0.3
        PACE Jasprit Bumrah | PACE Arshdeep Singh | PACE Ashwani Kumar | PACE Matheesha Pathirana*=28 | PACE Krish Bhagat=0.3 | PACE Navpreet Singh=0.3"""),
    "CSK": dict(captain="Ruturaj Gaikwad", players="""
        BAT Ruturaj Gaikwad | BAT Dewald Brevis* | BAT Sarfaraz Khan | BAT Ayush Mhatre | BAT Nitish Rana=0.5
        WK Sanju Samson | WK Urvil Patel | WK Kartik Sharma
        AR Daksh Kamra=0.3 | AR Shivam Dube | AR Jack Edwards* | AR Ramakrishna Ghosh | AR Samant Jakhar=5.2 | AR Jamie Overton* | AR Nathan Smith*=2 | AR Prashant Veer=0.3 | AR Anshul Kamboj | AR Shreyas Gopal | AR Akeal Hosein*
        SPIN Rahul Chahar | SPIN Noor Ahmad*
        PACE Avesh Khan=3.2 | PACE Tushar Deshpande=3.2 | PACE Gurjapneet Singh | PACE Mukesh Choudhary"""),
    "LSG": dict(captain=None, players="""
        BAT Aiden Markram* | BAT Uday Saharan=6.4 | BAT Akshat Raghuvanshi
        WK Nicholas Pooran* | WK Siddharth Joon=19.75 | WK Josh Inglis* | WK Mukul Choudhary
        AR Abdul Samad | AR Sam Curran* | AR Ayush Badoni | AR Shahbaz Ahmed | AR Emanjot Singh Chahal=0.3 | AR Rohan Rana=0.3 | AR Arshin Kulkarni
        SPIN Kuldeep Yadav | SPIN Digvesh Rathi
        PACE Mayank Yadav | PACE Prince Yadav | PACE Deepak Chahar=4 | PACE Mohsin Khan | PACE Raj Limbani=0.3 | PACE Spencer Johnson*=2 | PACE Dushmantha Chameera*=1 | PACE Akash Singh | PACE Arjun Tendulkar"""),
    "PK": dict(captain="Shreyas Iyer", players="""
        BAT Shreyas Iyer | BAT Priyansh Arya | BAT Musheer Khan | BAT Harnoor Singh
        WK Prabhsimran Singh | WK Vishnu Vinod | WK Tejasvi Dahiya=0.8
        AR Hardik Pandya | AR Marcus Stoinis* | AR Shashank Singh | AR Ben Dwarshuis* | AR Cooper Connolly* | AR Azmatullah Omarzai* | AR Nikhil Chaudhary*=1 | AR Aman Khan=0.3
        SPIN Yuzvendra Chahal | SPIN Harpreet Brar | SPIN Kartik Chadha=0.65
        PACE Trent Boult*=5.2 | PACE Akash Deep=3.2 | PACE Vijaykumar Vyshak | PACE Yash Thakur | PACE Richard Gleeson*=1.5 | PACE Gurnoor Brar | PACE Xavier Bartlett*"""),
    "SRH": dict(captain=None, players="""
        BAT Abhishek Sharma | BAT Aniket Verma | BAT Ravichandran Smaran | BAT Shimron Hetmyer*=2 | BAT Heinrich Klaasen*
        WK Ishan Kishan | WK Abishek Porel=3 | WK Salil Arora | WK Ravi Singh=3.2 | WK Shai Hope*=3.8
        AR Nitish Kumar Reddy | AR Brydon Carse* | AR Harsh Dubey | AR Rachin Ravindra*=2
        SPIN Bailapudi Yeswanth=15.25 | SPIN Shivang Kumar | SPIN Krains Fuletra
        PACE Pat Cummins* | PACE Eshan Malinga* | PACE Sakib Hussain | PACE Praful Hinge | PACE T Natarajan | PACE Khaleel Ahmed | PACE Nathan Ellis* | PACE Abhilash Shetty=0.3"""),
    "GT": dict(captain="Shubman Gill", players="""
        BAT Yash Rathod=0.3 | BAT Shubman Gill | BAT Sai Sudharsan
        WK Anuj Rawat | WK Tom Banton* | WK Jos Buttler* | WK Kumar Kushagra
        AR Jason Holder* | AR Harshal Patel | AR Glenn Phillips* | AR Rashid Khan* | AR Nishant Sindhu | AR Manav Suthar | AR Washington Sundar | AR Rahul Tewatia | AR Suryansh Shedge | AR Md Kounain Quraishi=0.3
        SPIN R Sai Kishore | SPIN Jayant Yadav
        PACE Arshad Khan | PACE Ashok Sharma | PACE Mohammed Siraj | PACE Anrich Nortje*=3.2 | PACE Prasidh Krishna | PACE Kagiso Rabada*"""),
}


def parse(block):
    out = []
    for tok in block.replace("\n", "|").split("|"):
        if not tok.strip():
            continue
        role, name = tok.strip().split(" ", 1)
        price = None
        if "=" in name:
            name, price = name.split("=")
            price = float(price)
        overseas = name.endswith("*")
        out.append(dict(name=name.rstrip("*").strip(), role=role, overseas=overseas, price_cr=price))
    return out


def main():
    teams, total_bought, total_spend = {}, 0, 0.0
    for code, t in TEAMS.items():
        rows = parse(t["players"])
        names = [r["name"] for r in rows]
        assert len(names) == len(set(names)), f"{code}: duplicate names"
        assert len(rows) <= 25, f"{code}: {len(rows)} players > 25"
        overseas = [r["name"] for r in rows if r["overseas"]]
        assert len(overseas) <= 8, f"{code}: {len(overseas)} overseas > 8"
        buys = {r["name"]: r["price_cr"] for r in rows if r["price_cr"] is not None}
        total_bought += len(buys)
        total_spend += sum(buys.values())
        prev = PREV["teams"][code]
        teams[code] = {
            "full_name": prev["full_name"],
            "abbreviation": code,
            "captain": t["captain"],
            "home_ground": prev["home_ground"],
            "squad": names,
            "overseas": overseas,
            "roles": {r["name"]: r["role"] for r in rows},
            "auction_buys_cr": buys,
            "new_this_season": sorted(set(names) - set(prev["squad"])),
        }
        print(f"{code}: {len(rows)} players, {len(overseas)} overseas, {len(buys)} bought, "
              f"{len(teams[code]['new_this_season'])} not in 2026 squad")
    print(f"TOTAL bought={total_bought} spend={total_spend:.2f} cr")
    assert total_bought == 68, "expected 68 players sold"
    assert abs(total_spend - 223.25) < 0.05, "expected INR 223.25 cr spent"

    data = {
        "season": "IPL 2027",
        "auction": {"date": "2026-12-16", "venue": "Goa", "players_sold": 68, "spend_cr": 223.25},
        "teams": teams,
        "notes": {
            "captains": "null = not announced at auction time (KKR: Ben Stokes expected; LSG, SRH open).",
            "roles": "BAT batter, WK keeper, AR allrounder, SPIN spinner, PACE fast bowler (Cricinfo categories).",
            "new_this_season": "Names absent from the team's 2026 squad: auction buys, trades, and spelling changes.",
            "sources": [
                "https://www.cricinfo.com/story/how-the-squads-stack-up-after-the-ipl-2027-auction-1567296",
                "https://www.cricbuzz.com/cricket-news/141305/ipl-2027-auction-squads-as-they-happen-cricbuzzcom",
                "https://sportstar.thehindu.com/cricket/ipl/ipl-news/ipl-2027-auction-players-sold-and-unsold-list-teams-squads-updated/article71818105.ece",
            ],
        },
    }
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
