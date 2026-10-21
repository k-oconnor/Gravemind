# Frozen recurrent composition

Single-pass checkpoint: 260,300,800 training targets, step 127,100.

No further training. Same 64 validation windows per domain. Alpha damps the entire added pass (blocks + attention), leaving the trained first pass unchanged. Alpha zero reproduces baseline logits exactly. These are out-of-training-distribution depth interventions, not tests of a trained multi-pass curriculum.

| Condition | Weighted NLL | Delta vs one pass | Edu | Web | Books |
|---|---:|---:|---:|---:|---:|
| one_pass | 4.6206 | +0.0000 | 4.6147 | 4.7060 | 4.3999 |
| two_full | 6.0728 | +1.4522 | 6.1010 | 6.0587 | 5.9459 |
| three_full | 6.7671 | +2.1465 | 6.8275 | 6.8062 | 6.2871 |
| two_alpha_0.1 | 4.6562 | +0.0356 | 4.6532 | 4.7343 | 4.4399 |
| two_alpha_0.25 | 4.8314 | +0.2108 | 4.8350 | 4.8907 | 4.6317 |
| two_alpha_0.5 | 5.2801 | +0.6595 | 5.2963 | 5.3028 | 5.1151 |
| three_alpha_0.1 | 4.7538 | +0.1332 | 4.7564 | 4.8198 | 4.5403 |
| three_alpha_0.25 | 5.2220 | +0.6013 | 5.2460 | 5.2542 | 4.9812 |
| three_alpha_0.5 | 5.9554 | +1.3347 | 6.0052 | 5.9753 | 5.5969 |

## one_pass

Prompt: The purpose of a map is to (greedy)

 the same.
The first step of the first time of the first time of the first time of the first time of the first time of the first time, the first time, the first time of the first time, the first time, the first time of the first time of the first time, the first time, the first time of the first time of the first time, the first time of the first time, the first time, the first time, was the first time

Prompt: The purpose of a map is to (sampled, T=0.8, top-k=40)

 see how some parts of it and other things we look at how they can move them. And they're not sure to the same. We
first word on the word “bait” you to the word of an artist’s “dis” of the book that would never write to the language.
A very unsurely writing when it comes to answer when I thought mythology and how my work, I did not understand, I was

Prompt: The old man (greedy)

, the most important aspect of the world.
The most important aspect of the world is the world of the world. The world is the largest of the world is the largest of the world, and the world is the largest of the world. The world is the largest of the world is the largest of the world. The world is the largest of the world is that the world is that the world is that the world is that the world is that the world is that the world

Prompt: The old man (sampled, T=0.8, top-k=40)

agers's largest of an African-American government in Europe. Policy Society
Americans, and the U.S. Portal Facebook of Nigeria, Rudio Filty, Angeron-free Lower Fair and Large, Test Betty Saint-Man Gerh.
This is a role in EMC. Remember to the M

Prompt: She picked up the cup and (greedy)

 the crowds of the crowded the crowded the crowded the crowded in the crowded by the crowded in the crowd.
The codding of the crowded the cocket. The crowd of the crowded the crowd of the crowded the crowded the cards of the cards of the cards

Prompt: She picked up the cup and (sampled, T=0.8, top-k=40)

 a tinque with its stars, with great-free-off-nicked on a dinner.
- Bate, and Both the lock-room.
- The first place was that at a tension of the carts, which in telescopefully the rest of the same pure of the seed, and with more and more like the chapters of water-sulating the terrific


## two_full

Prompt: The purpose of a map is to (greedy)

 the first is the first is the first of the first is the first is that the first is that is that is that is that is that is that isedossiblealled in the firstssaaaaa, the first is that is that is that isedossiblealled in the firstssa was in the firstssed in the firstsssed in the firstssssed in the firstssssssss

Prompt: The purpose of a map is to (sampled, T=0.8, top-k=40)

 make the development of FT FS Ter Wa BD DF Tes PC DR O C C C C CM
M RS PT PS E DD C C C C D E SM MA BC TM DP Sul St S GP T T T T, F to the CR, E Es H E and T PF C CD D Ter S. W. T S. C

Prompt: The old man (greedy)

, the first is the first is the first is the first is that the first is that is that is that is that is that is that isedossiblealled in the firstssa is in the firstssaaaa, the first is in the firstssa, the first is in the firstssa is in the firstssaaa, the first is in the firstssssssssssss

Prompt: The old man (sampled, T=0.8, top-k=40)

 and the mirri MT PD H and the TT Py Pic B. A DU SP C C Prom in F O FR L DA O L Ga C C L S M E. L C H S. D T S S A, GM A P H C C L L K T cells B L. D C O E V A PS C C F S P L SP. C C D C C

Prompt: She picked up the cup and (greedy)


s.






























































































Prompt: She picked up the cup and (sampled, T=0.8, top-k=40)

 S. Sh. GP H. T Hy Sk Ma K Sit G, H,, the C. C G PT F and B P N PL E F S. C C O S and F L H. B D C D E A P MD G to T PD T. E (A V. M EN
M E VD D. St. O N D H W P. V C PP C C


## three_full

Prompt: The purpose of a map is to (greedy)

 theoriessssssssssssssssssssssssssssssssss. The Caa Caa Ca Ca C C C C C C C C C C C C C C Cital C Cital C Cital C Cital C Cital C Cital C Cital C Cital C Cital C Cital C Cul C Cul

Prompt: The purpose of a map is to (sampled, T=0.8, top-k=40)

 BMB Lories FA SD H, C HS PVMA FD L PVP C C C Pract ND St MM GD RR A TC C C L Hul St C. Vs SP T L F CRS M F Ter HR CLL St St. M HW VM Gro Z HM ES OS SF E. CL C B HP C

Prompt: The old man (greedy)

sulatessssssssssssssssssssss. The Ca Ca Ca C C C C C C C C C C C C C C C C C C C C Cital C Cital C Cital C Cital C Cital C Cital C Cital C Culul C Cul C Cul C Cul C Cul C Cul C Culs C

Prompt: The old man (sampled, T=0.8, top-k=40)

agess a FP Bure SC Hro CRs D B BI MM LMM TM CP SK E FP M C GD. GP H GM C G F to K FM K B DR D K RP R N S TP SD SM R V, A C T G- N C BS Sp HRM C L RM L K DM ES M MS C

Prompt: She picked up the cup and (greedy)

 Tor Tories Tories CD C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C C Cital C Cital C Cital C Cital C C

Prompt: She picked up the cup and (sampled, T=0.8, top-k=40)

 LD to R FA WD SA N CT BD K LE L T SS Es C C C HU NS St SS A T. R L H Fs C W EC RF M M SL TM B. PT. F SP SR B C TA K WM M P (M CT N Ch SLM C D. T GH PM ES BS C C


## two_alpha_0.1

Prompt: The purpose of a map is to (greedy)

 the first step of the first time of the first time of the first time of the first time of the first time, the first time of the first time, the first time, the first time of the first time, the first time of the first time, the first time of the first time was the first time was the first time of the first time of the first time of the first time of the first time, the first time, the first time was the first time of

Prompt: The purpose of a map is to (sampled, T=0.8, top-k=40)

 see the Puori-S. CCRC. The USB (TPMSULC) is used to treat the Ocean and GAGC. A number of the HIV or "Traven to the TRFCA) ID (TTFC) for the first time of the US HRCMMACA (2002) ECHFRAUTTEPT

Prompt: The old man (greedy)

, the most important aspect of the world, the world is the world is that the world is that the world is that the world is that the world is that is that it is not to the world. The most common of the world is that the most common in the world is that the most common in the world is that the most common of the world is that is that it is notable to the world. The most common of the world is that the most common in the

Prompt: The old man (sampled, T=0.8, top-k=40)

ifest life; we need to make our a hurger. We see that have had to see our society. We have to the hidden people who want to do their own to see those who have a little money at a little bit in a little, that would not like any money. We don't see that in the widespread or pay.
Callus a little lunchy fan or if you have the way to keep the world

Prompt: She picked up the cup and (greedy)

 the first time of the first time of the first time of the first time, the first time of the first time, the first time of the first time, the first time, the first time was the first time of the first time of the first time, the first time of the year, was the first time of the first time of the year, the first time of the year, the first time of the year, the first time of the year, the first time of

Prompt: She picked up the cup and (sampled, T=0.8, top-k=40)

 pump over 2:10.

Fer, which had to keep it.”

“Well, it’s
to know how to take her, to me!”

“Let me to go—that’s what was not going, for me to say if she would have
to him, to keep and that she
dark them.

If a
in the
stairs you to a
a
of your
the

