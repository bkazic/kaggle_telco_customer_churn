
pošiljam nalogo, kot dogovorjeno.

Če so kakšne dileme ali pomisleki, povezani z izvedbo naloge, zapišite predpostavko in delajte naprej v skladu z njo. Tudi to je eden od vidikov naloge. 🙂
Če pa so kakšna splošna vprašanja glede naloge, mi kar sporočite.





Testna naloga za kandidate – delovno mesto: AI inženir (m/ž)
Prediktivna analitika
Uvod
Prek naloge ovrednotimo vašo sposobnost za izvedbo celotnega poteka strojnega učenja. 
Problem, ki ga rešujete: telekomunikacijsko podjetje izgublja stranke zaradi konkurentov. Prodajno-marketinška ekipa potrebuje sistem za napovedovanje, katere stranke bodo verjetno odšle v naslednjem mesecu, da lahko tem strankam ponudi neke spodbude, da bi ostale.

Podatki: uporabite množico Telco Customer Churn: Kaggle link

Ciljna spremenljivka: Odhod - Churn (Yes/No).

Naloga 
Ustvarite Jupyter Notebook (uporabite Python), ki zajema naslednje korake:
1.	Čiščenje podatkov in eksplorativna analiza:
o	Prepoznajte in odpravite morebitne težave s tipi podatkov (namig: poglejte TotalCharges).
o	Analizirajte porazdelitev ciljne spremenljivke.
o	Raziščite, kako kategorijske spremenljivke (kot je tip pogodbe (Contract type)) vplivajo na odhode.
2.	Predobdelava in oblikovanje značilk (feature-jev):
o	Ustvarite vsaj 1 novo značilko, ki izhaja iz obstoječih podatkov (npr. povprečni mesečni stroški v obdobju, ko je še stranka tega podjetja).
o	Primerno skalirajte numerične značilke.
3.	Treniranje modela:
o	Trenirajte ustrezni klasifikacijski model za to nalogo. Argumentirajte, zakaj ste izbrali določen model.
o	Izvedite križno validacijo, da preprečite preveliko prilagajanje (overfitting).
4.	Ocena modela:
o	Odhod (churn) je običajno neuravnotežen razred. Izberite metrike, ki odražajo to dejstvo.
o	Vizualizirajte rezultate.
5.	Vidik programiranja:
o	Vaša koda mora biti modularna (funkcije/razredi, z ustrezno strukturo in berljivostjo).
o	Opišite (programska izvedba tega pa ni potrebna), kako bi ta model izpostavili prek REST API, ki bi ga lahko uporabljal CRM sistem prodajno-marketinške ekipe.
Kaj naj vsebuje rešitev:
•	Povezava do GitHub repozitorija, ki vsebuje vaš Jupyter Notebook.
•	Za upravitelja knjižnic in projekta uporabite sistem uv. V repozitorij z rešitvijo torej vključite pyproject.toml in uv.lock.
•	V repozitorij dodajte še README.md, ki na kratko opisuje:
o	vaš pristop, 
o	rezultate metrik in 
o	kako uporabiti celoto.

