import { Link as RouterLink } from "react-router-dom";
import { Alert, Box, Button, Chip, Paper, Typography } from "@mui/material";
import { Cols, Loading, Page } from "../components/common";
import { useApi } from "../hooks";
import type { Architecture } from "../types";

export default function ModelZoo() {
  const { data, error, loading } = useApi<{ trainable_tasks: string[]; models: Architecture[] }>("/api/models");
  const tasks = [...new Set(data?.models.map((m) => m.task) ?? [])];
  return (
    <Page title="Model Zoo" subtitle="Architectures registered with the training engine. New ones are added as plugins, without touching the engine.">
      <Loading error={error} loading={loading}>
        {data && (
          <Box sx={{ display: "grid", gap: 3 }}>
            {tasks.map((task) => (
              <Box key={task}>
                <Typography variant="h6" sx={{ mb: 1, textTransform: "capitalize" }}>{task}</Typography>
                <Cols min={270}>
                  {data.models.filter((m) => m.task === task).map((m) => (
                    <Paper key={m.id} variant="outlined" sx={{ p: 2, display: "flex", flexDirection: "column", gap: 1 }}>
                      <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
                        <Typography sx={{ fontWeight: 600, flex: 1 }}>{m.display_name}</Typography>
                        <Chip size="small" label={m.family} variant="outlined" />
                      </Box>
                      <Typography variant="body2" color="text.secondary" sx={{ flex: 1 }}>{m.description}</Typography>
                      <Box sx={{ display: "flex", gap: 0.5, flexWrap: "wrap" }}>
                        <Chip size="small" label={`default ${m.default_image_size}px`} />
                        {m.pretrained_available && <Chip size="small" color="primary" variant="outlined" label="pretrained" />}
                        {m.source !== "builtin" && <Chip size="small" color="secondary" label={m.source} />}
                      </Box>
                      <Box sx={{ display: "flex", gap: 1 }}>
                        <Button component={RouterLink} to={`/models/${m.name}`}>Details</Button>
                        <Button component={RouterLink} to={`/train?model=${m.name}`} variant="outlined">Train</Button>
                      </Box>
                    </Paper>
                  ))}
                </Cols>
              </Box>
            ))}
            <Alert severity="info">
              Trainable tasks in this build: {data.trainable_tasks.join(", ")}. Object detection (YOLO) and segmentation
              (FCN, U-Net, DeepLabV3) are not implemented yet, so they are not listed.
            </Alert>
          </Box>
        )}
      </Loading>
    </Page>
  );
}
