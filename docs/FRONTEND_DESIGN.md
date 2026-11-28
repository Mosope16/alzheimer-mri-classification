# Frontend Design Document: Alzheimer's MRI Classification

## Intent & Why
Build a polished, portfolio-ready React frontend that connects to the existing FastAPI backend for Alzheimer's disease MRI classification. The frontend must provide an intuitive UX for uploading brain MRI images, selecting models, viewing predictions, and visualizing Grad-CAM heatmaps.

## Goals
- **Portfolio-quality UI** using shadcn/ui (Radix UI + Tailwind CSS)
- **Type-safe** TypeScript throughout with Zod validation
- **Accessible** components with proper ARIA attributes
- **Responsive** design that works on desktop and mobile
- **Clean API integration** with React Query for server state

## Non-Goals
- User authentication/accounts
- Batch processing multiple images
- Training pipeline UI
- Model comparison dashboard (single image at a time)

## Backend API Contract (from `app/backend/schemas.py`)

| Endpoint | Method | Request | Response |
|----------|--------|---------|----------|
| `/health` | GET | — | `{ status, models_loaded[], device }` |
| `/models` | GET | — | `{ models[] }` |
| `/predict` | POST | `{ image: base64, model_name }` | `{ predicted_class, confidence, probabilities{} }` |
| `/gradcam` | POST | `{ image: base64, model_name, target_class? }` | `{ heatmap[][], predicted_class, confidence }` |

Available models: `custom_cnn`, `resnet50`, `efficientnet_b0`
Classes: `NonDemented`, `VeryMildDemented`, `MildDemented`, `ModerateDemented`

## Component Architecture

```
app/frontend/
├── src/
│   ├── components/
│   │   ├── ui/                 # shadcn/ui base components
│   │   ├── UploadZone.tsx      # Drag-drop + click to upload MRI
│   │   ├── ModelSelector.tsx   # Dropdown for model selection
│   │   ├── PredictionCard.tsx  # Shows prediction + confidence bar
│   │   ├── GradCAMOverlay.tsx  # Heatmap overlay on original image
│   │   ├── ProbabilityChart.tsx# Bar chart of class probabilities
│   │   └── ErrorToast.tsx      # Error display
│   ├── hooks/
│   │   ├── useApi.ts           # API client with React Query
│   │   └── useImageUpload.ts   # File → base64 conversion
│   ├── lib/
│   │   ├── api.ts              # Typed API functions
│   │   ├── utils.ts            # cn(), base64 helpers
│   │   └── validations.ts      # Zod schemas
│   ├── pages/
│   │   └── Index.tsx           # Main page composition
│   ├── App.tsx
│   ├── main.tsx
│   └── index.css               # Tailwind + shadcn/ui styles
├── package.json
├── tsconfig.json
├── vite.config.ts
├── tailwind.config.js
└── components.json             # shadcn/ui config
```

## UI/UX Decisions

### Layout
- **Single-page layout** with centered card (max-w-3xl)
- **Header**: Project title + subtitle
- **Upload Zone**: Large drag-drop area with preview
- **Model Selector**: Below upload, before prediction
- **Results Section**: Appears after prediction
  - Prediction card (class + confidence)
  - Probability bar chart
  - Grad-CAM toggle + overlay view

### Color Scheme (Tailwind + shadcn/ui)
- Use default slate/neutral palette
- **Confidence colors**: Green (≥80%), Yellow (50-80%), Red (<50%)
- **Grad-CAM**: Jet colormap overlay with opacity slider

### Interactions
1. **Upload**: Click or drag-drop → preview shows → auto-predict on model change
2. **Model change**: Re-runs prediction with current image
3. **Grad-CAM**: Toggle button → fetches heatmap → overlays on preview
4. **Loading states**: Skeleton loaders for prediction + Grad-CAM
5. **Errors**: Toast notifications (Sonner)

## API Integration (React Query)

```typescript
// lib/api.ts
export const api = {
  health: () => fetch('/health').then(r => r.json()),
  models: () => fetch('/models').then(r => r.json()),
  predict: (body) => fetch('/predict', {method:'POST', body:JSON.stringify(body)}).then(r => r.json()),
  gradcam: (body) => fetch('/gradcam', {method:'POST', body:JSON.stringify(body)}).then(r => r.json()),
}
```

- **Base URL**: `http://localhost:8000` (dev), configurable via `VITE_API_URL`
- **React Query**: Cache predictions by `{imageHash, modelName}`, Grad-CAM by same key
- **Error handling**: Global error boundary + per-mutation toasts

## Validation (Zod)

```typescript
// lib/validations.ts
export const uploadSchema = z.object({
  file: z.instanceof(File).refine(f => f.type.startsWith('image/')),
  model: z.enum(['custom_cnn', 'resnet50', 'efficientnet_b0']),
})
```

## Accessibility
- All interactive elements: keyboard navigable, focus visible
- Upload zone: `role="button"`, `aria-label`, accepts Enter/Space
- Images: `alt` text describing content
- Color contrast: WCAG AA minimum
- Live regions for prediction results

## Responsive Breakpoints
- **Mobile** (<640px): Stacked layout, full-width upload
- **Tablet** (640-1024px): Centered card, comfortable padding
- **Desktop** (>1024px): Max-width card, side-by-side probability chart + Grad-CAM

## Implementation Order
1. Initialize Vite + React + TypeScript + Tailwind
2. Install & configure shadcn/ui (Button, Card, Select, Progress, Tabs, Tooltip, Sonner)
3. Build base components (UploadZone, ModelSelector, PredictionCard)
4. Build GradCAMOverlay with canvas-based heatmap rendering
5. Connect API layer with React Query
6. Compose Index page
7. Polish: loading states, error toasts, animations
8. Test end-to-end with running backend