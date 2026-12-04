import torch
import torch.nn as nn

from modelos_v2 import TransformerLSC_V2


class TransformerLSC_V3(TransformerLSC_V2):

    def __init__(self, modo):

        super().__init__(modo)

        # Nuevas proyecciones geometricas
        if modo != "visual":

            dimensiones = [

                (21 * 11, 20),   # Mano izquierda
                (21 * 11, 20),   # Mano derecha
                (25 * 7, 16),    # Pose
                (478 * 4, 8)     # Rostro

            ]

            self.geo_regiones = nn.ModuleList([

                nn.Sequential(
                    nn.Linear(entrada, salida),
                    nn.LayerNorm(salida)
                )

                for entrada, salida in dimensiones

            ])


    def geometria(self, g):

        # Recuperar coordenadas XYZ
        coords = g[..., :1635].reshape(
            *g.shape[:2], 545, 3
        )

        # Recuperar mascaras
        mask = g[..., 1635:].unsqueeze(-1)

        # Referencia: primeros cuatro cuadros
        c0 = coords[:, :4]
        m0 = mask[:, :4]

        n0 = m0.sum(
            dim=1,
            keepdim=True
        )

        ref0 = (
            (c0 * m0).sum(dim=1, keepdim=True)
            / n0.clamp_min(1)
        )

        # Referencia alternativa si no hay
        # detecciones validas al inicio
        ref_total = (
            (coords * mask).sum(dim=1, keepdim=True)
            / mask.sum(dim=1, keepdim=True).clamp_min(1)
        )

        ref = torch.where(
            n0 > 0,
            ref0,
            ref_total
        )

        # Desplazamiento respecto a la referencia
        delta = (coords - ref) * mask

        regiones = []

        # Procesamiento independiente de las manos
        for a, b in [(0, 21), (21, 42)]:

            c = coords[:, :, a:b]
            m = mask[:, :, a:b]
            mov = delta[:, :, a:b]

            # El primer punto es la muñeca
            m_local = m * m[:, :, :1]

            local = (
                c - c[:, :, :1]
            ) * m_local

            mano = torch.cat(
                [c, mov, local, m, m_local],
                dim=-1
            ).flatten(2)

            regiones.append(mano)

        # Pose corporal
        pose = torch.cat(

            [
                coords[:, :, 42:67],
                delta[:, :, 42:67],
                mask[:, :, 42:67]
            ],

            dim=-1

        ).flatten(2)

        regiones.append(pose)

        # Rostro: variaciones temporales
        rostro = torch.cat(

            [
                delta[:, :, 67:],
                mask[:, :, 67:]
            ],

            dim=-1

        ).flatten(2)

        regiones.append(rostro)

        # Proyectar cada region
        representaciones = [

            capa(region)

            for capa, region in zip(
                self.geo_regiones,
                regiones
            )

        ]

        return torch.cat(
            representaciones,
            dim=-1
        )


    def forward(self, g, v):

        if self.modo == "geometrico":

            x = self.geometria(g)

        elif self.modo == "visual":

            x = self.vision(v)

        else:

            g = self.geometria(g)
            v = self.vision(v)

            fusion = self.fusion(
                torch.cat([g, v], dim=-1)
            )

            # Fusion con conexion residual visual
            x = v + 0.5 * fusion

        # Codificacion posicional
        x = self.dropout(
            x + self.posicion[:, :x.size(1)]
        )

        # Transformer
        x = self.encoder(x)

        # Agregacion temporal
        x = x.mean(dim=1)

        return self.clasificador(x)