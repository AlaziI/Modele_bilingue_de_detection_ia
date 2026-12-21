import { useId } from "react";

// Jauge semi-circulaire de la probabilité IA (0 à 100 %) : arc en dégradé avec halo,
// graduations tous les 10 %, repère du seuil de décision.
export default function Jauge({ probabilite, seuil = 0.5, taille = 190 }) {
  const id = useId().replace(/:/g, "");
  const r = 78;
  const cx = 100;
  const cy = 94;
  const point = (p, rayon = r) => {
    const angle = Math.PI * (1 - p);
    return [cx + rayon * Math.cos(angle), cy - rayon * Math.sin(angle)];
  };
  const arc = (p) => {
    const [x, y] = point(p);
    return `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${x} ${y}`;
  };
  const classe = probabilite >= seuil ? "ia" : "humain";
  const valeur = Math.round(probabilite * 100);
  const [sx1, sy1] = point(seuil, r - 13);
  const [sx2, sy2] = point(seuil, r + 13);

  return (
    <svg viewBox="0 0 200 116" width={taille} role="img" className={`jauge ${classe}`}
         aria-label={`Probabilité IA : ${valeur} %, seuil ${Math.round(seuil * 100)} %`}>
      <defs>
        <linearGradient id={`g-${id}`} x1="0" x2="1" y1="0" y2="0">
          <stop offset="0%" className="arret-1" />
          <stop offset="100%" className="arret-2" />
        </linearGradient>
        <filter id={`h-${id}`} x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="3.2" />
        </filter>
      </defs>
      {Array.from({ length: 11 }, (_, i) => {
        const [x1, y1] = point(i / 10, r + 12);
        const [x2, y2] = point(i / 10, r + (i % 5 ? 15 : 18));
        return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} className="jauge-graduation" />;
      })}
      <path d={arc(1)} className="jauge-fond" />
      {probabilite > 0.004 && (
        <>
          <path d={arc(probabilite)} className="jauge-halo" stroke={`url(#g-${id})`} filter={`url(#h-${id})`} />
          <path d={arc(probabilite)} className="jauge-valeur" stroke={`url(#g-${id})`} />
        </>
      )}
      <line x1={sx1} y1={sy1} x2={sx2} y2={sy2} className="jauge-seuil" />
      <text x={cx} y={cy - 16} textAnchor="middle" className="jauge-texte">{valeur}<tspan className="jauge-pc">%</tspan></text>
      <text x={cx} y={cy + 12} textAnchor="middle" className="jauge-legende">PROBABILITÉ IA</text>
    </svg>
  );
}
