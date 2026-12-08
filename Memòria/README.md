# Memòria LaTeX

- Fitxer principal: `memoria.tex`
- Classe: `TFUOC.cls`
- Recursos gràfics i icones de l'estil UOC: es mantenen en aquest directori.

Compila des d'aquesta carpeta amb una distribució LaTeX que inclogui les dependències del document:

```powershell
latexmk -pdf -interaction=nonstopmode memoria.tex
```

La compilació no s'ha validat automàticament en aquest repositori; si apareixen errors, revisa el primer error fatal del fitxer `.log`.
