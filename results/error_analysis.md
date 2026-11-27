# Error analysis (logistic regression, test split)

Confusion matrix: TN = 11060, FP = 1204, FN = 1275, TP = 11137. False positives (negative reviews called positive): 1204; false negatives: 1275.

## Accuracy by slice

| Slice | n | LogReg acc | NB acc |
|---|---|---|---|
| short (<100 tokens) | 3007 | 0.9026 | 0.8789 |
| medium (100-299) | 15786 | 0.8987 | 0.8589 |
| long (>=300) | 5883 | 0.9002 | 0.8548 |
| contains negation | 22101 | 0.8996 | 0.8585 |
| no negation | 2575 | 0.8994 | 0.8765 |
| low confidence (p in 0.4-0.6) | 1586 | 0.5277 | 0.5631 |
| high confidence (p<0.1 or >0.9) | 15600 | 0.9811 | 0.9624 |

## Most influential features (global)

Positive: `excel`, `great`, `7`, `7 10`, `perfect`, `recommend`, `favorit`, `fun`, `best`, `love`, `enjoi`, `amaz`, `8 10`, `8`, `beauti`

Negative: `worst`, `bad`, `disappoint`, `bore`, `wast`, `aw`, `4 10`, `poor`, `dull`, `poorli`, `wors`, `fail`, `not`, `annoi`, `horribl`

## Confident false positives (negative reviews predicted positive)

**test_3553** · true = negative · P(positive) = 0.999

> this film has the language, the style and the attitude down ... plus greats rides from occy (a world champ) and the great jerry lopez. john philbin as turtle has the surf pidgin down, and the surfing scenes are still the best ever. a true classic that can be s...

Top contributions (w·x): `great` +1.42, `best` +0.62, `true` +0.55, `still` +0.46, `ride` +0.43, `best ever` +0.41

**test_3757** · true = negative · P(positive) = 0.999

> i went to see this 3 nights ago here in cork, ireland. it was the world premiere of it, in the tiny cinema in the triskel arts centre as part of the cork film festival. i found "strange fruit" to be an excellent movie. it is a bit rough around the edges, but f...

Top contributions (w·x): `excel` +1.00, `7 10` +0.71, `7` +0.61, `recommend` +0.44, `bit` +0.40, `highli recommend` +0.35

**test_9543** · true = negative · P(positive) = 0.997

> lois weber's film "hypocrites" was and still kind of is a very bold and daring film. i enjoyed it and was very impressed by the filming and story of it. the priest sees the hypocrisy of the people in his church and tries to show them the "naked" truth. the peo...

Top contributions (w·x): `fail` -0.78, `great` +0.41, `differ` +0.37, `veri` +0.36, `veri good` +0.35, `incred` +0.35

**test_12061** · true = negative · P(positive) = 0.996

> this movie was pure genius. john waters is brilliant. it is hilarious and i am not sick of it even after seeing it about 20 times since i bought it a few months ago. the acting is great, although ricki lake could have been better. and johnny depp is magnificen...

Top contributions (w·x): `favorit` +0.82, `great` +0.67, `beauti` +0.52, `hilari` +0.51, `brilliant` +0.51, `todai` +0.50

## Confident false negatives (positive reviews predicted negative)

**test_15208** · true = positive · P(positive) = 0.001

> **spoilers ahead** it is really unfortunate that a movie so well produced turns out to be such a disappointment. i thought this was full of (silly) clichés and that it basically tried to hard. to the (american) guys out there: how many of you spend your time j...

Top contributions (w·x): `bad` -0.82, `horribl` -0.76, `disappoint` -0.70, `tri` -0.51, `ridicul` -0.43, `look like` -0.41

**test_23038** · true = positive · P(positive) = 0.003

> haggard: the movie is the real life story of ryan dunn, and his girlfriend who cheated on him, also with the help from his two friend, 1. a skate boarder who lives for nothing, and, 2. a trying-to-be funny scientist (which doesn't really work) played by bam ma...

Top contributions (w·x): `bad` -0.75, `worst` -0.68, `7 10` +0.65, `bore` -0.59, `7` +0.56, `attempt` -0.38

**test_22298** · true = positive · P(positive) = 0.005

> what is he supposed to be? he was a kid in the past,... and the future? this movie had a lot of problems. is he a ghost, or just a strong kid. man,... what a piece of crap. i'm still confused. also, is he supposed to be an abortion? strange. very strange. this...

Top contributions (w·x): `suppos` -1.21, `mess` -1.03, `not NOT_worth` -0.75, `oh` -0.73, `NOT_worth` -0.66, `strong` +0.65

**test_15074** · true = positive · P(positive) = 0.006

> when the movie first started i thought cheesy. the first ten minutes were really boring. after the slow beginning and some of the soap opera antics, i started liking it. the plot was different than anything i had ever seen. now, was it a horror? not really. it...

Top contributions (w·x): `bore` -0.94, `bad` -0.70, `veri entertain` +0.44, `start` -0.38, `not` -0.37, `soap opera` -0.36

## Borderline errors (P close to 0.5)

**test_17546** · true = positive · P(positive) = 0.500

> the reviews for rendition generally haven't been favorable, so i waited until it moved to the local discount theatre to see it. the film tells the story of anwar el-ibrahimi, an american-egyptian scientist who is plucked from his international flight and haule...

Top contributions (w·x): `disappoint` -0.57, `great` +0.54, `poorli` -0.46, `save` -0.28, `enjoi` +0.27, `not` -0.26

**test_14663** · true = positive · P(positive) = 0.500

> i feel extremely sad for some of the people who have been reviewing this film. it is apparent that their standards are so high that they will never be able to enjoy a film just for enjoyment sake. or, perhaps, their enjoyment is derived from the act of picking...

Top contributions (w·x): `enjoy` +0.53, `not` -0.31, `plot` -0.24, `NOT_express` -0.24, `bit` +0.24, `NOT_even` -0.23

## Correct examples - positive

**test_13684** · true = positive · P(positive) = 1.000

> this is one of bruce's most underrated films in my opinion, its an awesome heartwarming film, with a neat story and an amazing performance from bruce willis!. all the characters are great, and i thought willis and spencer breslin were just awesome together, pl...

Top contributions (w·x): `amaz` +0.87, `great` +0.81, `must see` +0.61, `awesom` +0.55, `best` +0.52, `excel` +0.51

**test_20804** · true = positive · P(positive) = 1.000

> this is a solid underrated little thriller, that has thrills-a plenty, with a cool story, sandra bullock is terrific!. all the characters are great, and i was surprised by how unpredictable it was as there were only a few predictable moments, plus sandra bullo...

Top contributions (w·x): `excel` +0.85, `great` +0.79, `amaz` +0.68, `recommend` +0.63, `surprisingli` +0.52, `highli recommend` +0.51

## Correct examples - negative

**test_4267** · true = negative · P(positive) = 0.000

> i knew it was going to be awful but not this awful!!, as it's one of the most boring movies i have ever seen, not a damn thing happens!. all the characters are dull, and the story is stupid and incredibly boring!,plus the ending is especially lame!. the only r...

Top contributions (w·x): `bore` -1.11, `dull` -0.86, `aw` -0.66, `terribl` -0.63, `horribl` -0.54, `laughabl` -0.54

**test_8542** · true = negative · P(positive) = 0.000

> (contains really bad spoilers) so what can i say about this....it's a really horrible and awful movie!!.too much cgi and special effects....you could tell how fake the ridiculous baby is!!.please at least go watch "dungeons and dragons" which is another terrib...

Top contributions (w·x): `bad` -1.57, `ridicul` -0.98, `stupid` -0.78, `aw` -0.74, `horribl` -0.61, `NOT_recommend` -0.58

