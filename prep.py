"""prep.py – cleans the 8 Excel tables -> tourism_clean.csv.  Usage: python prep.py [folder_with_xlsx]"""
import sys, pandas as pd
src = sys.argv[1] if len(sys.argv) > 1 else "."
rd = lambda f: pd.read_excel(f"{src}/{f}.xlsx")
t, item, typ, mode = rd("Transaction"), rd("Item"), rd("Type"), rd("Mode")
n0 = len(t)
t = t.drop_duplicates("TransactionId").dropna(subset=["UserId", "AttractionId", "Rating", "VisitMode"])
t = t[t.Rating.between(1, 5) & t.VisitMonth.between(1, 12)]
t["VisitMode"] = t.VisitMode.map(mode.set_index("VisitModeId").VisitMode)
t = t[t.VisitMode.notna() & (t.VisitMode != "-")]
# DATA TRAP: City.xlsx ids 1-3 are Cameroon/Chad cities, but Item addresses are all Indonesia -> map manually
item["Destination"] = item.AttractionCityId.map({1: "Bali", 2: "Malang (East Java)", 3: "Yogyakarta"})
item["AttractionType"] = item.AttractionTypeId.map(typ.set_index("AttractionTypeId").AttractionType)
df = t.merge(item[["AttractionId", "Attraction", "AttractionType", "Destination"]], on="AttractionId", how="left")
df["Date"] = pd.to_datetime(dict(year=df.VisitYear, month=df.VisitMonth, day=1))
df["Season"] = df.VisitMonth.map(lambda m: "Dry (May-Sep)" if 5 <= m <= 9 else "Wet (Oct-Apr)")
df["UserVisits"] = df.groupby("UserId").TransactionId.transform("count")
df.to_csv("tourism_clean.csv", index=False)
print(f"rows {n0} -> {len(df)} | users {df.UserId.nunique()} | attractions {df.AttractionId.nunique()} | nulls {int(df.isna().sum().sum())}")
