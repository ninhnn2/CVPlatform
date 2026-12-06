import { useMemo, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import {
  AppBar, Box, Chip, CssBaseline, Drawer, IconButton, List, ListItemButton, ListItemIcon, ListItemText,
  ThemeProvider, Toolbar, Tooltip, Typography, createTheme, useMediaQuery,
} from "@mui/material";
import DashboardIcon from "@mui/icons-material/SpaceDashboard";
import DatasetIcon from "@mui/icons-material/PermMedia";
import ZooIcon from "@mui/icons-material/Hub";
import NewIcon from "@mui/icons-material/PlayCircle";
import MonitorIcon from "@mui/icons-material/MonitorHeart";
import HistoryIcon from "@mui/icons-material/Science";
import EvalIcon from "@mui/icons-material/Insights";
import RegistryIcon from "@mui/icons-material/Inventory2";
import SettingsIcon from "@mui/icons-material/Settings";
import LabelIcon from "@mui/icons-material/AutoFixHigh";
import QaIcon from "@mui/icons-material/FactCheck";
import DebugIcon from "@mui/icons-material/BugReport";
import LearnIcon from "@mui/icons-material/School";
import MenuIcon from "@mui/icons-material/Menu";
import DarkIcon from "@mui/icons-material/DarkMode";
import LightIcon from "@mui/icons-material/LightMode";
import { useSystem } from "./hooks";
import Dashboard from "./pages/Dashboard";
import Datasets from "./pages/Datasets";
import DatasetDetail from "./pages/DatasetDetail";
import ModelZoo from "./pages/ModelZoo";
import ModelDetail from "./pages/ModelDetail";
import NewTraining from "./pages/NewTraining";
import Monitor from "./pages/Monitor";
import JobDetail from "./pages/JobDetail";
import Experiments from "./pages/Experiments";
import Compare from "./pages/Compare";
import EvaluationPage from "./pages/Evaluation";
import Registry from "./pages/Registry";
import Settings from "./pages/Settings";
import { ProjectDetail, ProjectList } from "./pages/Labeling";
import AnnotationQA from "./pages/AnnotationQA";
import Debugger from "./pages/Debugger";
import LearningLab from "./pages/LearningLab";

const NAV = [
  { to: "/", label: "Dashboard", icon: <DashboardIcon /> },
  { to: "/datasets", label: "Datasets", icon: <DatasetIcon /> },
  { to: "/labeling", label: "Auto Labeling", icon: <LabelIcon /> },
  { to: "/qa", label: "Annotation QA", icon: <QaIcon /> },
  { to: "/models", label: "Model Zoo", icon: <ZooIcon /> },
  { to: "/train", label: "Training", icon: <NewIcon /> },
  { to: "/monitor", label: "Training Monitor", icon: <MonitorIcon /> },
  { to: "/experiments", label: "Experiments", icon: <HistoryIcon /> },
  { to: "/evaluation", label: "Model Evaluation", icon: <EvalIcon /> },
  { to: "/debugger", label: "Model Debugger", icon: <DebugIcon /> },
  { to: "/learn", label: "CNN Learning Lab", icon: <LearnIcon /> },
  { to: "/registry", label: "Model Registry", icon: <RegistryIcon /> },
  { to: "/settings", label: "Settings", icon: <SettingsIcon /> },
];
const WIDTH = 228;

export default function App() {
  const [mode, setMode] = useState<"dark" | "light">(() => (localStorage.getItem("theme") as any) ?? "dark");
  const theme = useMemo(() => createTheme({
    palette: {
      mode,
      primary: { main: mode === "dark" ? "#4fd1c5" : "#0f766e" },
      secondary: { main: "#f6ad55" },
      background: mode === "dark" ? { default: "#0d1117", paper: "#161b22" } : { default: "#f4f6f8", paper: "#ffffff" },
    },
    shape: { borderRadius: 8 },
    typography: { fontSize: 13, h5: { fontWeight: 600 }, h6: { fontWeight: 600, fontSize: "1rem" } },
    components: {
      MuiPaper: { styleOverrides: { root: { backgroundImage: "none" } } },
      MuiTableCell: { styleOverrides: { root: { padding: "7px 12px" }, head: { fontWeight: 600, whiteSpace: "nowrap" } } },
      MuiButton: { defaultProps: { size: "small" }, styleOverrides: { root: { textTransform: "none" } } },
      MuiTextField: { defaultProps: { size: "small" } },
      MuiSelect: { defaultProps: { size: "small" } },
    },
  }), [mode]);
  const wide = useMediaQuery("(min-width:1000px)");
  const [open, setOpen] = useState(false);
  const { pathname } = useLocation();
  const { current } = useSystem(2);
  const gpu = current?.gpu.gpus[0];

  const nav = (
    <Box sx={{ width: WIDTH }}>
      <Toolbar sx={{ gap: 1 }}>
        <ZooIcon color="primary" />
        <Typography variant="h6" noWrap>CV Platform</Typography>
      </Toolbar>
      <List dense sx={{ px: 1 }}>
        {NAV.map((n) => {
          const active = n.to === "/" ? pathname === "/" : pathname.startsWith(n.to) ||
            (n.to === "/monitor" && pathname.startsWith("/jobs")) || (n.to === "/experiments" && pathname.startsWith("/compare"));
          return (
            <ListItemButton key={n.to} component={NavLink} to={n.to} selected={active} onClick={() => setOpen(false)}
              sx={{ borderRadius: 1.5, mb: 0.25 }}>
              <ListItemIcon sx={{ minWidth: 36, color: active ? "primary.main" : "text.secondary" }}>{n.icon}</ListItemIcon>
              <ListItemText primary={n.label} />
            </ListItemButton>
          );
        })}
      </List>
    </Box>
  );

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <Box sx={{ display: "flex", minHeight: "100vh" }}>
        <Drawer variant={wide ? "permanent" : "temporary"} open={wide || open} onClose={() => setOpen(false)}
          sx={{ width: wide ? WIDTH : 0, flexShrink: 0 }}>{nav}</Drawer>
        <Box sx={{ flex: 1, minWidth: 0 }}>
          <AppBar position="sticky" color="default" elevation={0} sx={{ borderBottom: 1, borderColor: "divider" }}>
            <Toolbar variant="dense" sx={{ gap: 1 }}>
              {!wide && <IconButton onClick={() => setOpen(true)} aria-label="menu"><MenuIcon /></IconButton>}
              <Box sx={{ flex: 1 }} />
              {gpu ? (
                <Tooltip title={`${gpu.name} · ${gpu.temperature_c ?? "?"} °C`}>
                  <Chip size="small" variant="outlined" color="primary"
                    label={`GPU ${gpu.utilization}% · ${(gpu.memory_used_mb / 1024).toFixed(1)}/${(gpu.memory_total_mb / 1024).toFixed(1)} GB`} />
                </Tooltip>
              ) : current && <Chip size="small" variant="outlined" label="CPU only" />}
              {current && <Chip size="small" variant="outlined" label={`CPU ${current.cpu_percent.toFixed(0)}% · RAM ${current.ram_percent.toFixed(0)}%`} />}
              <Tooltip title="Toggle dark mode">
                <IconButton onClick={() => { const m = mode === "dark" ? "light" : "dark"; setMode(m); localStorage.setItem("theme", m); }}>
                  {mode === "dark" ? <LightIcon /> : <DarkIcon />}
                </IconButton>
              </Tooltip>
            </Toolbar>
          </AppBar>
          <Box component="main" sx={{ p: { xs: 2, md: 3 }, maxWidth: pathname.startsWith("/qa/") ? 2200 : 1500, mx: "auto" }}>
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/datasets" element={<Datasets />} />
              <Route path="/datasets/:id" element={<DatasetDetail />} />
              <Route path="/models" element={<ModelZoo />} />
              <Route path="/models/:name" element={<ModelDetail />} />
              <Route path="/train" element={<NewTraining />} />
              <Route path="/monitor" element={<Monitor />} />
              <Route path="/jobs/:id" element={<JobDetail />} />
              <Route path="/experiments" element={<Experiments />} />
              <Route path="/compare" element={<Compare />} />
              <Route path="/evaluation" element={<EvaluationPage />} />
              <Route path="/registry" element={<Registry />} />
              <Route path="/settings" element={<Settings />} />
              <Route path="/labeling" element={<ProjectList />} />
              <Route path="/labeling/:id" element={<ProjectDetail />} />
              <Route path="/qa" element={<AnnotationQA />} />
              <Route path="/qa/:projectId" element={<AnnotationQA />} />
              <Route path="/debugger" element={<Debugger />} />
              <Route path="/learn" element={<LearningLab />} />
              <Route path="/learn/:topic" element={<LearningLab />} />
              <Route path="*" element={<Typography>Page not found.</Typography>} />
            </Routes>
          </Box>
        </Box>
      </Box>
    </ThemeProvider>
  );
}
