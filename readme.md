# Untitled
Nick Carrick

# NHL Player Contract Valuation and Salary-Cap Analysis

**Nick Carrick**

## Introduction

Professional hockey teams have to make important financial decisions
when signing and retaining players. Every team has a limited amount of
salary-cap space, meaning that spending too much on one player can limit
the ability to sign other players.

The purpose of this project is to evaluate NHL players based on their
performance statistics, contract length, and annual average salary. By
comparing player production with contract costs, we can identify which
players provide the strongest value for their salary.

The main objective is to develop a player valuation model and simulate
how an NHL team could allocate its salary-cap space to build a
competitive roster. The analysis uses NHL player statistics and contract
information from the 2024–25 season.

## Reviewing player contract decisions

NHL teams have limited salary-cap space when considering signing a
player.

Player A might have excellent offensive production but require a \$9
million annual contract. Player B might produce fewer points but only
require \$3 million.

The team must decide whether the additional production from Player A is
worth spending an extra \$6 million.

## Importing Libraries and Loading Data

Here we import the necessary libraries and load the dataset containing
NHL player statistics and contract information for the 2024–25 season
displaying the first few rows of the dataset.

``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('NHL 2024-25 Player Stats_Contracts - Stats.csv')
print('Dataset shape:', df.shape)
df.head()
```

    Dataset shape: (1139, 40)

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Team | Conference | Division | Team.Rk | Player.name | Player.ascii | Age | Pos | Pos.grouped | GP | ... | ATOI | ATOI.min | FOW | FOL | FO% | BLK | HIT | TAKE | GIVE | Awards |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | Minnesota Wild | Western | Central | 1 | Matt Boldy | Matt Boldy | 23.0 | LW | F | 82 | ... | 20:17 | 20.28 | 58 | 67 | 46.4 | 69 | 52 | 43 | 84 | ASnhl-11 |
| 1 | Minnesota Wild | Western | Central | 2 | Marco Rossi | Marco Rossi | 23.0 | C | F | 82 | ... | 18:15 | 18.25 | 464 | 528 | 46.8 | 41 | 62 | 18 | 60 | NaN |
| 2 | Minnesota Wild | Western | Central | 3 | Kirill Kaprizov | Kirill Kaprizov | 27.0 | LW | F | 41 | ... | 22:28 | 22.47 | 0 | 2 | 0.0 | 17 | 16 | 12 | 59 | ASnhl-7,Hart-16 |
| 3 | Minnesota Wild | Western | Central | 4 | Mats Zuccarello | Mats Zuccarello | 37.0 | LW | F | 69 | ... | 19:39 | 19.65 | 14 | 21 | 40.0 | 48 | 32 | 29 | 77 | NaN |
| 4 | Minnesota Wild | Western | Central | 5 | Frédérick Gaudreau | Frederick Gaudreau | 31.0 | C | F | 82 | ... | 15:40 | 15.67 | 529 | 568 | 48.2 | 61 | 47 | 24 | 50 | Byng-18 |

<p>5 rows × 40 columns</p>
</div>

## Cleaning and Organizing Data

The salary information initially contains dollar signs and commas, so we
convert it into numeric values. We also separated forwards and
defensemen because their responsibilities and statistics are different.

The grouping step combines statistics for players who appeared for
multiple teams during the season. This prevents counting the same player
multiple times in our analysis. Finally, we remove records with missing
salaries or no games played.

``` python
for col in ["AAV", "Value"]:

    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False),
        errors="coerce"
    )


numeric_columns = [
    "Age", "GP", "Length", "G", "A", "PTS",
    "+/-", "SOG", "BLK", "HIT", "TAKE"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")


players = df[df["Pos.grouped"].isin(["F", "D"])].copy()


players = players.dropna(subset=["Player.ascii"])


sum_columns = [
    "GP", "G", "A", "PTS", "+/-",
    "SOG", "BLK", "HIT", "TAKE"
]


player_stats = players.groupby(
    ["Player.ascii", "Pos.grouped"]
)[sum_columns].sum().reset_index()


player_info = players.groupby(
    ["Player.ascii", "Pos.grouped"]
).agg({
    "Player.name": "first",
    "Age": "first",
    "AAV": "first",
    "Value": "first",
    "Length": "first",
    "Team": lambda x: ", ".join(sorted(set(x.dropna())))
}).reset_index()


players = pd.merge(
    player_info,
    player_stats,
    on=["Player.ascii", "Pos.grouped"]
)


players = players[
    (players["AAV"] > 0) &
    (players["GP"] >= 30)
].copy()

print(players.shape)

players.head()
```

    (653, 17)

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Player.ascii | Pos.grouped | Player.name | Age | AAV | Value | Length | Team | GP | G | A | PTS | +/- | SOG | BLK | HIT | TAKE |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | A.J. Greer | F | A.J. Greer | 28.0 | 850000 | 1700000 | 2 | Florida Panthers | 81 | 6 | 11 | 17 | 4 | 86 | 30 | 222 | 8 |
| 1 | Aaron Ekblad | D | Aaron Ekblad | 28.0 | 6100000 | 48800000 | 8 | Florida Panthers | 56 | 3 | 30 | 33 | 11 | 106 | 64 | 90 | 23 |
| 2 | Aatu Raty | F | Aatu Räty | 22.0 | 775000 | 1550000 | 2 | Vancouver Canucks | 33 | 7 | 4 | 11 | -1 | 34 | 7 | 80 | 2 |
| 3 | Adam Boqvist | D | Adam Boqvist | 24.0 | 850000 | 850000 | 1 | Florida Panthers, New York islanders | 35 | 4 | 10 | 14 | -9 | 40 | 19 | 13 | 4 |
| 4 | Adam Edstrom | F | Adam Edstrom | 24.0 | 975000 | 1950000 | 2 | New York Rangers | 51 | 5 | 4 | 9 | -5 | 40 | 34 | 94 | 7 |

</div>

## Calculating Per-Game Statistics

Players do not all play the same number of games. Comparing total points
alone could favor players who played more games. I calculated statistics
per game to make comparisons more consistent. For example, a player with
60 points in 60 games averages one point per game. A player with 70
points in 82 games averages approximately 0.85 points per game.

``` python
for col in ["G", "A", "PTS", "SOG", "BLK", "HIT", "TAKE"]:

    players[col + "_per_game"] = players[col] / players["GP"]

players["PlusMinus_per_game"] = players["+/-"] / players["GP"]

players.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Player.ascii | Pos.grouped | Player.name | Age | AAV | Value | Length | Team | GP | G | ... | HIT | TAKE | G_per_game | A_per_game | PTS_per_game | SOG_per_game | BLK_per_game | HIT_per_game | TAKE_per_game | PlusMinus_per_game |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | A.J. Greer | F | A.J. Greer | 28.0 | 850000 | 1700000 | 2 | Florida Panthers | 81 | 6 | ... | 222 | 8 | 0.074074 | 0.135802 | 0.209877 | 1.061728 | 0.370370 | 2.740741 | 0.098765 | 0.049383 |
| 1 | Aaron Ekblad | D | Aaron Ekblad | 28.0 | 6100000 | 48800000 | 8 | Florida Panthers | 56 | 3 | ... | 90 | 23 | 0.053571 | 0.535714 | 0.589286 | 1.892857 | 1.142857 | 1.607143 | 0.410714 | 0.196429 |
| 2 | Aatu Raty | F | Aatu Räty | 22.0 | 775000 | 1550000 | 2 | Vancouver Canucks | 33 | 7 | ... | 80 | 2 | 0.212121 | 0.121212 | 0.333333 | 1.030303 | 0.212121 | 2.424242 | 0.060606 | -0.030303 |
| 3 | Adam Boqvist | D | Adam Boqvist | 24.0 | 850000 | 850000 | 1 | Florida Panthers, New York islanders | 35 | 4 | ... | 13 | 4 | 0.114286 | 0.285714 | 0.400000 | 1.142857 | 0.542857 | 0.371429 | 0.114286 | -0.257143 |
| 4 | Adam Edstrom | F | Adam Edstrom | 24.0 | 975000 | 1950000 | 2 | New York Rangers | 51 | 5 | ... | 94 | 7 | 0.098039 | 0.078431 | 0.176471 | 0.784314 | 0.666667 | 1.843137 | 0.137255 | -0.098039 |

<p>5 rows × 25 columns</p>
</div>

## Exploring AAV by Position

Here we explore the average annual value (AAV) of players by their
position. The bar chart shows that defensemen generally receive higher
salaries than forwards.

``` python
position_salary = players.groupby("Pos.grouped")["AAV"].agg(
    ["mean", "median"]
)

print(position_salary)

position_salary["mean"].plot(
    kind="bar",
    title="Average Annual Salary by Position",
    ylabel="Average Salary ($)",
    xlabel="Position"
)

plt.xticks(rotation=0)
plt.show()
```

                         mean     median
    Pos.grouped                         
    D            3.868607e+06  3500000.0
    F            3.816239e+06  3000000.0

![](readme_files/figure-commonmark/cell-5-output-2.png)

## Player Production vs AAV

Here we explore the relationship between player production (points per
game) and their annual average value (AAV). The scatter plot shows that
higher-scoring players tend to have higher salaries, but there is some
variation within each position.

``` python
for position in ["F", "D"]:

    subset = players[players["Pos.grouped"] == position]

    plt.scatter(
        subset["PTS_per_game"],
        subset["AAV"],
        label=position
    )

plt.title("Player Production vs Annual Salary")

plt.xlabel("Points Per Game")

plt.ylabel("Annual Average Value ($)")

plt.legend()

plt.show()
```

![](readme_files/figure-commonmark/cell-6-output-1.png)

## Salary and Points Correlation by Position

Correlation measures the relationship between two variables. A positive
number means salaries and points per game tend to increase together. A
negative number means they tend to move in opposite directions. A
correlation closer to zero indicates a weaker linear relationship. This
helps answer whether salaries are closely associated with scoring
production, although it does not prove that higher salaries cause better
performance.

``` python
for position in ["F", "D"]:

    subset = players[players["Pos.grouped"] == position]

    correlation = subset["AAV"].corr(
        subset["PTS_per_game"]
    )

    print(position, "Salary and Points Correlation:", round(correlation, 3))
```

    F Salary and Points Correlation: 0.802
    D Salary and Points Correlation: 0.687

## Performance Score Calculation

I calculated a performance score between 0 and 100. Forwards receive
more weight for points and goals, while defensemen receive more weight
for blocks and defensive contributions. Each statistic is ranked against
other players at the same position. The weighted scores are then
combined into one overall measure. For example, a score of 90 indicates
that a player ranks highly relative to other players at the same
position using our selected statistics.

``` python
forward_weights = {
    "PTS_per_game": 0.30,
    "G_per_game": 0.15,
    "SOG_per_game": 0.10,
    "HIT_per_game": 0.10,
    "TAKE_per_game": 0.10,
    "PlusMinus_per_game": 0.25
}


defense_weights = {
    "PTS_per_game": 0.20,
    "BLK_per_game": 0.25,
    "HIT_per_game": 0.15,
    "TAKE_per_game": 0.10,
    "SOG_per_game": 0.10,
    "PlusMinus_per_game": 0.20
}

players["Performance_Score"] = np.nan

for position, weights in [
    ("F", forward_weights),
    ("D", defense_weights)
]:

    mask = players["Pos.grouped"] == position

    values = players.loc[mask, list(weights.keys())].copy()

    for col in values.columns:
        values[col] = values[col].fillna(values[col].median())

    ranks = values.rank(pct=True)

    score = pd.Series(0, index=values.index)

    for col, weight in weights.items():
        score += ranks[col] * weight

    players.loc[mask, "Performance_Score"] = score * 100

players.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Player.ascii | Pos.grouped | Player.name | Age | AAV | Value | Length | Team | GP | G | ... | TAKE | G_per_game | A_per_game | PTS_per_game | SOG_per_game | BLK_per_game | HIT_per_game | TAKE_per_game | PlusMinus_per_game | Performance_Score |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | A.J. Greer | F | A.J. Greer | 28.0 | 850000 | 1700000 | 2 | Florida Panthers | 81 | 6 | ... | 8 | 0.074074 | 0.135802 | 0.209877 | 1.061728 | 0.370370 | 2.740741 | 0.098765 | 0.049383 | 35.271868 |
| 1 | Aaron Ekblad | D | Aaron Ekblad | 28.0 | 6100000 | 48800000 | 8 | Florida Panthers | 56 | 3 | ... | 23 | 0.053571 | 0.535714 | 0.589286 | 1.892857 | 1.142857 | 1.607143 | 0.410714 | 0.196429 | 69.228261 |
| 2 | Aatu Raty | F | Aatu Räty | 22.0 | 775000 | 1550000 | 2 | Vancouver Canucks | 33 | 7 | ... | 2 | 0.212121 | 0.121212 | 0.333333 | 1.030303 | 0.212121 | 2.424242 | 0.060606 | -0.030303 | 42.239953 |
| 3 | Adam Boqvist | D | Adam Boqvist | 24.0 | 850000 | 850000 | 1 | Florida Panthers, New York islanders | 35 | 4 | ... | 4 | 0.114286 | 0.285714 | 0.400000 | 1.142857 | 0.542857 | 0.371429 | 0.114286 | -0.257143 | 25.130435 |
| 4 | Adam Edstrom | F | Adam Edstrom | 24.0 | 975000 | 1950000 | 2 | New York Rangers | 51 | 5 | ... | 7 | 0.098039 | 0.078431 | 0.176471 | 0.784314 | 0.666667 | 1.843137 | 0.137255 | -0.098039 | 24.645390 |

<p>5 rows × 26 columns</p>
</div>

## Top Players by Performance Score

This section identifies the top players at each position based on their
performance score. The purpose is to identify players who contribute
across several statistical categories, rather than relying exclusively
on points.

``` python
for position in ["F", "D"]:

    top_players = players[
        players["Pos.grouped"] == position
    ].sort_values(
        "Performance_Score",
        ascending=False
    )

    print("Top players:", position)

    print(
        top_players[
            ["Player.name", "Team", "GP", "PTS",
             "AAV", "Performance_Score"]
        ].head(10)
    )
```

    Top players: F
              Player.name                   Team  GP  PTS       AAV  \
    495    Leon Draisaitl        Edmonton Oilers  71  106  14000000   
    179    Connor McDavid        Edmonton Oilers  67  100  12500000   
    97      Brandon Hagel    Tampa Bay Lightning  82   90   6500000   
    479   Kirill Kaprizov         Minnesota Wild  41   56   9000000   
    619  Nathan MacKinnon     Colorado Avalanche  79  116  12600000   
    72    Auston Matthews  Toronto Maple Leafers  67   78  13250000   
    645   Nikita Kucherov    Tampa Bay Lightning  78  121   9500000   
    26      Alex Ovechkin    Washington Capitals  65   73   9500000   
    241    Dylan Holloway        St. Louis Blues  77   63   2290457   
    790       Seth Jarvis    Carolina Hurricanes  73   67   7420087   

         Performance_Score  
    495          90.035461  
    179          88.912530  
    97           88.835697  
    479          88.132388  
    619          87.872340  
    72           87.836879  
    645          87.777778  
    26           87.328605  
    241          87.281324  
    790          87.216312  
    Top players: D
               Player.name                              Team  GP  PTS      AAV  \
    518   MacKenzie Weegar                    Calgary Flames  81   47  6250000   
    172     Colton Parayko                   St. Louis Blues  64   36  6500000   
    127         Cale Makar                Colorado Avalanche  80   92  9000000   
    622         Neal Pionk                     Winnepeg Jets  69   39  7000000   
    244      Dylan Samberg                     Winnepeg Jets  60   20  5750000   
    614      Moritz Seider                 Detroit Red Wings  82   46  8550000   
    355        Jake Walman  Edmonton Oilers, San Jose Sharks  65   40  3400000   
    37   Alexander Romanov                New York islanders  64   20  6250000   
    822      Thomas Chabot                   Ottawa Senators  80   45  8000000   
    203      Darnell Nurse                   Edmonton Oilers  76   33  9250000   

         Performance_Score  
    518          93.043478  
    172          85.326087  
    127          80.630435  
    622          79.489130  
    244          79.021739  
    614          77.586957  
    355          77.369565  
    37           76.913043  
    822          76.380435  
    203          76.304348  

## Salary Tiers and Performance Comparison

We separate players into four salary groups within their respective
positions. The groups are based on salary rankings, not arbitrary dollar
amounts. This allows us to compare the lowest-paid players with the
highest-paid players. We then calculate average salary, performance
score, and points per game for each group.

``` python
players["Salary_Rank"] = players.groupby(
    "Pos.grouped"
)["AAV"].rank(method="first", pct=True)


players["Salary_Tier"] = pd.cut(
    players["Salary_Rank"],
    bins=[0, 0.25, 0.50, 0.75, 1.01],
    labels=["Low", "Lower-Middle", "Upper-Middle", "High"],
    include_lowest=True
)


tier_summary = players.groupby(
    ["Pos.grouped", "Salary_Tier"]
)[["AAV", "Performance_Score", "PTS_per_game"]].mean()

print(tier_summary)
```

                                       AAV  Performance_Score  PTS_per_game
    Pos.grouped Salary_Tier                                                
    D           Low           8.869591e+05          36.138444      0.220710
                Lower-Middle  2.250144e+06          42.991754      0.243418
                Upper-Middle  4.520764e+06          56.001907      0.281806
                High          7.776399e+06          65.594453      0.554391
    F           Low           8.853095e+05          34.578746      0.298583
                Lower-Middle  2.074600e+06          40.497346      0.340588
                Upper-Middle  4.292771e+06          55.386112      0.535241
                High          7.984627e+06          69.864010      0.839451

## Player Performance by Salary Tier

This section visualizes the average performance score of players within
each salary tier, separated by position. It helps to identify whether
higher-paid players consistently outperform lower-paid players.

``` python
tier_plot = tier_summary.reset_index()

for position in ["F", "D"]:

    subset = tier_plot[
        tier_plot["Pos.grouped"] == position
    ]

    plt.plot(
        subset["Salary_Tier"].astype(str),
        subset["Performance_Score"],
        marker="o",
        label=position
    )

plt.title("Player Performance by Salary Tier")

plt.xlabel("Salary Tier")

plt.ylabel("Average Performance Score")

plt.legend(title="Position")

plt.show()
```

![](readme_files/figure-commonmark/cell-11-output-1.png)

## Average Salary by Contract Length

This section examines the average salary of players based on the length
of their contracts, separated by position. It helps to identify trends
in salary relative to contract duration.

``` python
contract_summary = players.groupby(
    ["Pos.grouped", "Length"]
)[["AAV", "Performance_Score"]].mean().reset_index()

print(contract_summary)

for position in ["F", "D"]:

    subset = contract_summary[
        contract_summary["Pos.grouped"] == position
    ]

    plt.plot(
        subset["Length"],
        subset["AAV"] / 1000000,
        marker="o",
        label=position
    )

plt.title("Average Salary by Contract Length")

plt.xlabel("Contract Length (Years)")

plt.ylabel("Average AAV ($ Millions)")

plt.legend()

plt.show()
```

       Pos.grouped  Length           AAV  Performance_Score
    0            D       1  1.203448e+06          34.720765
    1            D       2  1.784843e+06          39.196027
    2            D       3  2.491216e+06          47.048472
    3            D       4  4.757292e+06          58.417120
    4            D       5  4.429190e+06          55.998913
    5            D       6  5.643518e+06          58.589976
    6            D       7  7.106429e+06          61.917935
    7            D       8  7.558969e+06          66.881074
    8            F       1  1.377823e+06          34.256558
    9            F       2  2.247947e+06          40.978368
    10           F       3  2.350334e+06          47.533047
    11           F       4  4.515513e+06          51.913681
    12           F       5  5.118333e+06          60.818164
    13           F       6  4.922826e+06          56.040703
    14           F       7  6.689911e+06          64.209700
    15           F       8  8.509348e+06          73.167291

![](readme_files/figure-commonmark/cell-12-output-2.png)

## Salary Efficiency by Position

This section evaluates the efficiency of player salaries by calculating
the performance score per \$1 million of average annual value (AAV). It
helps to identify which positions provide the best value for the money
spent.

``` python
players["AAV_Millions"] = players["AAV"] / 1000000

players["Score_Per_Million"] = (
    players["Performance_Score"] /
    players["AAV_Millions"]
)

benchmark = players.groupby(
    "Pos.grouped"
)["Score_Per_Million"].median()

print("Position Efficiency Benchmarks:")

print(benchmark)
```

    Position Efficiency Benchmarks:
    Pos.grouped
    D    14.753129
    F    15.013969
    Name: Score_Per_Million, dtype: float64

## Estimating Player Contract Values

This section estimates the fair market value of player contracts based
on their performance score and the median efficiency benchmark for their
position. It helps to identify players whose actual salaries are above
or below the estimated benchmark value.

``` python
players["Position_Benchmark"] = players[
    "Pos.grouped"
].map(benchmark)

players["Benchmark_AAV"] = (
    players["Performance_Score"] /
    players["Position_Benchmark"]
) * 1000000

players["Contract_Value_Gap"] = (
    players["Benchmark_AAV"] - players["AAV"]
)

players["Value_Category"] = np.where(
    players["Contract_Value_Gap"] > 0,
    "Above Benchmark Value",
    "Below Benchmark Value"
)

players[
    ["Player.name", "Pos.grouped", "AAV",
     "Performance_Score", "Benchmark_AAV",
     "Contract_Value_Gap", "Value_Category"]
].head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Player.name | Pos.grouped | AAV | Performance_Score | Benchmark_AAV | Contract_Value_Gap | Value_Category |
|----|----|----|----|----|----|----|----|
| 0 | A.J. Greer | F | 850000 | 35.271868 | 2.349270e+06 | 1.499270e+06 | Above Benchmark Value |
| 1 | Aaron Ekblad | D | 6100000 | 69.228261 | 4.692446e+06 | -1.407554e+06 | Below Benchmark Value |
| 2 | Aatu Räty | F | 775000 | 42.239953 | 2.813377e+06 | 2.038377e+06 | Above Benchmark Value |
| 3 | Adam Boqvist | D | 850000 | 25.130435 | 1.703397e+06 | 8.533969e+05 | Above Benchmark Value |
| 4 | Adam Edstrom | F | 975000 | 24.645390 | 1.641497e+06 | 6.664973e+05 | Above Benchmark Value |
| 5 | Adam Fantilli | F | 950000 | 73.900709 | 4.922130e+06 | 3.972130e+06 | Above Benchmark Value |
| 6 | Adam Fox | D | 9500000 | 68.739130 | 4.659292e+06 | -4.840708e+06 | Below Benchmark Value |
| 7 | Adam Gaudette | F | 2000000 | 46.826241 | 3.118845e+06 | 1.118845e+06 | Above Benchmark Value |
| 9 | Adam Henrique | F | 3000000 | 44.001182 | 2.930683e+06 | -6.931721e+04 | Below Benchmark Value |
| 10 | Adam Klapka | F | 1250000 | 43.882979 | 2.922810e+06 | 1.672810e+06 | Above Benchmark Value |

</div>

## Identifying the best value players

The players whose estimated benchmark salaries exceed their actual
salaries by the greatest amount. These players could represent
attractive contracts because their statistical production is relatively
high compared with their annual salary. We should examine forwards and
defensemen separately because their performance scores are built using
different statistics.

``` python
top_forwards = players[
    players["Pos.grouped"] == "F"
].sort_values(
    "Contract_Value_Gap",
    ascending=False
)

print("Best Value Forwards")

print(
    top_forwards[
        ["Player.name", "AAV", "Benchmark_AAV",
         "Contract_Value_Gap"]
    ].head(10)
)


top_defensemen = players[
    players["Pos.grouped"] == "D"
].sort_values(
    "Contract_Value_Gap",
    ascending=False
)

print("Best Value Defensemen")

print(
    top_defensemen[
        ["Player.name", "AAV", "Benchmark_AAV",
         "Contract_Value_Gap"]
    ].head(10)
)
```

    Best Value Forwards
               Player.name      AAV  Benchmark_AAV  Contract_Value_Gap
    501       Logan Cooley   950000   4.934727e+06        3.984727e+06
    5        Adam Fantilli   950000   4.922130e+06        3.972130e+06
    241     Dylan Holloway  2290457   5.813341e+06        3.522884e+06
    191    Cutter Gauthier   950000   4.411180e+06        3.461180e+06
    85        Bobby McMann  1350000   4.513527e+06        3.163527e+06
    520  Macklin Celebrini   975000   4.062411e+06        3.087411e+06
    494       Leo Carlsson   950000   4.019503e+06        3.069503e+06
    363         Jamie Benn  1000000   4.012024e+06        3.012024e+06
    526       Marco Kasper   886667   3.845119e+06        2.958452e+06
    894     William Eklund   863333   3.750251e+06        2.886918e+06
    Best Value Defensemen
              Player.name      AAV  Benchmark_AAV  Contract_Value_Gap
    800   Simon Edvinsson   894167   4.733705e+06        3.839538e+06
    336   Jackson LaCombe   925000   4.756544e+06        3.831544e+06
    101     Brandt Clarke   863333   4.134716e+06        3.271383e+06
    491       Lane Hutson   950000   4.113350e+06        3.163350e+06
    430   Jordan Oesterle   775000   3.515835e+06        2.740835e+06
    216  Denton Mateychuk   886667   3.478997e+06        2.592330e+06
    233     Drew Helleson  1100000   3.620455e+06        2.520455e+06
    382        Jeff Petry   775000   3.291859e+06        2.516859e+06
    112       Brent Burns  1000000   3.415635e+06        2.415635e+06
    522    Marc Del Gaizo   775000   3.160715e+06        2.385715e+06

## Hypothetical Salary Cap

We establish the salary-cap limit and the number of players needed at
each position. The \$88 million budget is the historical 2024–25
ceiling, not the current NHL salary cap.We only select 18 skaters. We do
not include goaltenders or the remaining roster positions, so this is a
simplified roster simulation rather than a complete NHL payroll.

``` python
salary_cap = 88000000

roster_slots = {
    "F": 12,
    "D": 6
}

team_budget = pd.DataFrame({
    "Position": ["Forwards", "Defensemen"],
    "Roster_Slots": [12, 6],
    "Salary_Cap": [salary_cap, salary_cap]
})

print(team_budget)

print("Total Available Salary Budget: ${:,.0f}".format(salary_cap))
```

         Position  Roster_Slots  Salary_Cap
    0    Forwards            12    88000000
    1  Defensemen             6    88000000
    Total Available Salary Budget: $88,000,000

## Ranking Players

Here I rank every player based on performance efficiency. Players with
the highest performance score per \$1 million appear first. This gives
us a starting point for deciding which players provide the most
statistical value for their salary.

``` python
ranked_players = players.sort_values(
    "Score_Per_Million",
    ascending=False
)

ranked_players[
    ["Player.name", "Pos.grouped",
     "AAV", "Performance_Score",
     "Score_Per_Million"]
].head(20)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Player.name | Pos.grouped | AAV | Performance_Score | Score_Per_Million |
|----|----|----|----|----|----|
| 800 | Simon Edvinsson | D | 894167 | 69.836957 | 78.102811 |
| 501 | Logan Cooley | F | 950000 | 74.089835 | 77.989299 |
| 5 | Adam Fantilli | F | 950000 | 73.900709 | 77.790220 |
| 336 | Jackson LaCombe | D | 925000 | 70.173913 | 75.863690 |
| 101 | Brandt Clarke | D | 863333 | 61.000000 | 70.656398 |
| 191 | Cutter Gauthier | F | 950000 | 66.229314 | 69.715068 |
| 504 | Logan Stankoven | F | 814167 | 55.277778 | 67.894889 |
| 430 | Jordan Oesterle | D | 775000 | 51.869565 | 66.928471 |
| 423 | Jonny Brodzinski | F | 787500 | 52.606383 | 66.801756 |
| 357 | Jakob Pelletier | F | 775000 | 50.756501 | 65.492260 |
| 894 | William Eklund | F | 863333 | 56.306147 | 65.219500 |
| 526 | Marco Kasper | F | 886667 | 57.730496 | 65.109558 |
| 491 | Lane Hutson | D | 950000 | 60.684783 | 63.878719 |
| 519 | Mackie Samoskevich | F | 775000 | 49.468085 | 63.829787 |
| 494 | Leo Carlsson | F | 950000 | 60.348700 | 63.524947 |
| 382 | Jeff Petry | D | 775000 | 48.565217 | 62.664797 |
| 520 | Macklin Celebrini | F | 975000 | 60.992908 | 62.556829 |
| 795 | Shane Wright | F | 886667 | 54.633570 | 61.616785 |
| 335 | Jackson Blake | F | 905833 | 55.413712 | 61.174313 |
| 363 | Jamie Benn | F | 1000000 | 60.236407 | 60.236407 |

</div>

## Simulate Roster Construction

This is the actual roster simulation, which starts with highest ranked
players and keeps 2 conditions in mind: the number of roster slots for
each position and the remaining salary cap. When both conditions are
satisfied, the player is added to the roster and their AAV is deducted
from the remaining salary budget. The process continues until the
available roster positions are filled or no additional players can fit
under the budget. This is a greedy selection method. It is a
straightforward simulation, not a mathematically guaranteed optimal
roster.

``` python
selected_players = []

position_count = {
    "F": 0,
    "D": 0
}

remaining_cap = salary_cap

for index, player in ranked_players.iterrows():

    position = player["Pos.grouped"]

    if position_count[position] < roster_slots[position]:

        if player["AAV"] <= remaining_cap:

            selected_players.append(index)

            position_count[position] += 1

            remaining_cap -= player["AAV"]

roster = players.loc[selected_players].copy()

print("Selected Roster")

print(
    roster[
        ["Player.name", "Team", "Pos.grouped",
         "AAV", "Performance_Score",
         "Score_Per_Million"]
    ]
)

print("Number of Players Selected:", len(roster))

print("Total Salary: ${:,.0f}".format(roster["AAV"].sum()))

print("Remaining Salary Cap: ${:,.0f}".format(remaining_cap))
```

    Selected Roster
                Player.name                                 Team Pos.grouped  \
    800     Simon Edvinsson                    Detroit Red Wings           D   
    501        Logan Cooley           Utah Hockey Club (Mammoth)           F   
    5         Adam Fantilli                Columbus Blue Jackets           F   
    336     Jackson LaCombe                        Anaheim Ducks           D   
    101       Brandt Clarke                    Loas Angles Kings           D   
    191     Cutter Gauthier                        Anaheim Ducks           F   
    504     Logan Stankoven    Carolina Hurricanes, Dallas Stars           F   
    430     Jordan Oesterle   Boston Bruins, Nashville Predators           D   
    423    Jonny Brodzinski                     New York Rangers           F   
    357     Jakob Pelletier  Calgary Flames, Philadelphia Flyers           F   
    894      William Eklund                      San Jose Sharks           F   
    526        Marco Kasper                    Detroit Red Wings           F   
    491         Lane Hutson                   Montreal Canadiens           D   
    519  Mackie Samoskevich                     Florida Panthers           F   
    494        Leo Carlsson                        Anaheim Ducks           F   
    382          Jeff Petry                    Detroit Red Wings           D   
    520   Macklin Celebrini                      San Jose Sharks           F   
    795        Shane Wright                      Seattle Kracken           F   

            AAV  Performance_Score  Score_Per_Million  
    800  894167          69.836957          78.102811  
    501  950000          74.089835          77.989299  
    5    950000          73.900709          77.790220  
    336  925000          70.173913          75.863690  
    101  863333          61.000000          70.656398  
    191  950000          66.229314          69.715068  
    504  814167          55.277778          67.894889  
    430  775000          51.869565          66.928471  
    423  787500          52.606383          66.801756  
    357  775000          50.756501          65.492260  
    894  863333          56.306147          65.219500  
    526  886667          57.730496          65.109558  
    491  950000          60.684783          63.878719  
    519  775000          49.468085          63.829787  
    494  950000          60.348700          63.524947  
    382  775000          48.565217          62.664797  
    520  975000          60.992908          62.556829  
    795  886667          54.633570          61.616785  
    Number of Players Selected: 18
    Total Salary: $15,745,834
    Remaining Salary Cap: $72,254,166

## Calculate Salary Efficiency Hurdle

The hurdle rate represents the minimum performance efficiency of a
selected player at each position. It gives the team a benchmark for
evaluating additional players. For example, if a forward’s efficiency is
below the lowest efficiency of the selected forwards, the team would
need another reason to justify replacing an existing player.

``` python
hurdle_rate = roster.groupby(
    "Pos.grouped"
)["Score_Per_Million"].min()

print("Salary Efficiency Hurdle:")

print(hurdle_rate)

players["Hurdle_Rate"] = players[
    "Pos.grouped"
].map(hurdle_rate)

players["Above_Hurdle"] = (
    players["Score_Per_Million"] >
    players["Hurdle_Rate"]
)

players[
    ["Player.name", "Pos.grouped",
     "Score_Per_Million", "Hurdle_Rate",
     "Above_Hurdle"]
].head(15)
```

    Salary Efficiency Hurdle:
    Pos.grouped
    D    62.664797
    F    61.616785
    Name: Score_Per_Million, dtype: float64

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | Player.name      | Pos.grouped | Score_Per_Million | Hurdle_Rate | Above_Hurdle |
|-----|------------------|-------------|-------------------|-------------|--------------|
| 0   | A.J. Greer       | F           | 41.496315         | 61.616785   | False        |
| 1   | Aaron Ekblad     | D           | 11.348895         | 62.664797   | False        |
| 2   | Aatu Räty        | F           | 54.503165         | 61.616785   | False        |
| 3   | Adam Boqvist     | D           | 29.565217         | 62.664797   | False        |
| 4   | Adam Edstrom     | F           | 25.277323         | 61.616785   | False        |
| 5   | Adam Fantilli    | F           | 77.790220         | 61.616785   | True         |
| 6   | Adam Fox         | D           | 7.235698          | 62.664797   | False        |
| 7   | Adam Gaudette    | F           | 23.413121         | 61.616785   | False        |
| 9   | Adam Henrique    | F           | 14.667061         | 61.616785   | False        |
| 10  | Adam Klapka      | F           | 35.106383         | 61.616785   | False        |
| 11  | Adam Larsson     | D           | 14.256729         | 62.664797   | False        |
| 12  | Adam Lowry       | F           | 20.385525         | 61.616785   | False        |
| 13  | Adam Pelech      | D           | 11.406427         | 62.664797   | False        |
| 15  | Adrian Kempe     | F           | 14.912959         | 61.616785   | False        |
| 17  | Albert Johansson | D           | 28.135266         | 62.664797   | False        |

</div>

## Players who Exceed the Hurdle Rate

Here we identify players who are not currently on the roster but exceed
the hurdle rate for their position.

``` python
remaining_players = players[
    ~players.index.isin(roster.index)
].copy()

better_candidates = remaining_players[
    remaining_players["Above_Hurdle"] == True
].sort_values(
    "Score_Per_Million",
    ascending=False
)

print("Players Exceeding the Current Roster Hurdle:")

print(
    better_candidates[
        ["Player.name", "Pos.grouped",
         "AAV", "Score_Per_Million",
         "Hurdle_Rate"]
    ].head(15)
)
```

    Players Exceeding the Current Roster Hurdle:
    Empty DataFrame
    Columns: [Player.name, Pos.grouped, AAV, Score_Per_Million, Hurdle_Rate]
    Index: []

## Comparing Selected Roster Salary

This chart displays how the selected team’s salary is distributed
between forwards and defensemen. It helps management understand which
position group consumes more of the available budget.

``` python
roster_salary = roster.groupby(
    "Pos.grouped"
)["AAV"].sum()

print(roster_salary)

roster_salary.plot(
    kind="bar",
    title="Total Salary by Position in Selected Roster",
    ylabel="Total AAV ($)",
    xlabel="Position"
)

plt.xticks(rotation=0)

plt.show()
```

    Pos.grouped
    D     5182500
    F    10563334
    Name: AAV, dtype: int64

![](readme_files/figure-commonmark/cell-21-output-2.png)

## Actual vs Benchmark Salary

The horizontal axis represents the player’s actual annual salary. The
vertical axis represents the estimated benchmark salary. Players above
the diagonal line have estimated benchmark salaries higher than their
actual salaries. This means their statistical performance looks
relatively inexpensive. Players below the line have actual salaries
higher than their performance-based benchmarks. This chart helps
identify potential contract inefficiencies.

``` python
for position in ["F", "D"]:

    subset = players[
        players["Pos.grouped"] == position
    ]

    plt.scatter(
        subset["AAV"] / 1000000,
        subset["Benchmark_AAV"] / 1000000,
        label=position,
        alpha=0.6
    )

# Add a line representing equal actual and estimated salary
maximum = max(
    players["AAV"].max(),
    players["Benchmark_AAV"].max()
) / 1000000

plt.plot(
    [0, maximum],
    [0, maximum],
    linestyle="--",
    label="Equal Salary"
)

plt.title("Actual Salary vs Benchmark Salary")

plt.xlabel("Actual AAV ($ Millions)")

plt.ylabel("Benchmark AAV ($ Millions)")

plt.legend()

plt.show()
```

![](readme_files/figure-commonmark/cell-22-output-1.png)

## Final Results

Here are the final results of the analysis, including the average salary
by position, the relationship between salary and scoring, the best-value
forwards and defensemen, the selected roster, and the salary efficiency
hurdle.

``` python
average_salary = players.groupby(
    "Pos.grouped"
)["AAV"].mean()

print("1. Position with highest average salary:")
print(average_salary.idxmax())

print("\n2. Salary and scoring relationship:")

for position in ["F", "D"]:

    subset = players[
        players["Pos.grouped"] == position
    ]

    corr = subset["AAV"].corr(
        subset["PTS_per_game"]
    )

    print(position, round(corr, 3))

print("\n3. Best-value forwards:")

print(
    top_forwards[
        ["Player.name", "AAV", "Benchmark_AAV"]
    ].head(5)
)

print("\n4. Best-value defensemen:")

print(
    top_defensemen[
        ["Player.name", "AAV", "Benchmark_AAV"]
    ].head(5)
)

print("\n5. Roster simulation:")

print("Players selected:", len(roster))

print("Total salary: ${:,.0f}".format(roster["AAV"].sum()))

print("Remaining cap: ${:,.0f}".format(remaining_cap))


print("\n6. Salary efficiency hurdle:")

print(hurdle_rate)
```

    1. Position with highest average salary:
    D

    2. Salary and scoring relationship:
    F 0.802
    D 0.687

    3. Best-value forwards:
             Player.name      AAV  Benchmark_AAV
    501     Logan Cooley   950000   4.934727e+06
    5      Adam Fantilli   950000   4.922130e+06
    241   Dylan Holloway  2290457   5.813341e+06
    191  Cutter Gauthier   950000   4.411180e+06
    85      Bobby McMann  1350000   4.513527e+06

    4. Best-value defensemen:
             Player.name     AAV  Benchmark_AAV
    800  Simon Edvinsson  894167   4.733705e+06
    336  Jackson LaCombe  925000   4.756544e+06
    101    Brandt Clarke  863333   4.134716e+06
    491      Lane Hutson  950000   4.113350e+06
    430  Jordan Oesterle  775000   3.515835e+06

    5. Roster simulation:
    Players selected: 18
    Total salary: $15,745,834
    Remaining cap: $72,254,166

    6. Salary efficiency hurdle:
    Pos.grouped
    D    62.664797
    F    61.616785
    Name: Score_Per_Million, dtype: float64

## Conclusion

# Conclusion

The analysis provides a better understanding of how NHL teams can
evaluate player contracts using statistical performance and salary
information. The results allow us to compare forwards and defensemen,
identify relationships between salaries and production, and evaluate
players based on performance relative to their annual average value.

The contract valuation model helps identify players whose statistical
contributions appear strong compared with their current salaries. The
salary-cap simulation also demonstrates how teams could prioritize
player efficiency when building a roster with limited financial
resources. One important finding to consider is that the highest-paid
players are not necessarily the most efficient contracts. Teams should
consider both the production a player provides and the amount of
salary-cap space they consume.

There are limitations to this analysis. The performance scores use
selected statistics and assigned weights, and the dataset only covers
one NHL season. The model does not account for future injuries, player
development, age, contract clauses, or changes in performance.

Overall, this project demonstrates how data analytics can help NHL
organizations evaluate player contracts, identify potential salary
efficiencies, and make more informed roster decisions.
