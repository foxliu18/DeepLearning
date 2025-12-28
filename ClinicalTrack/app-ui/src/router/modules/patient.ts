import { patient } from "@/router/enums";
import {$t} from "@/plugins/i18n";
export default {
  path: "/patient",
  name: "Patient",
  redirect: "/patient/list",
  meta: {
    icon: "fa-solid:address-card",
    title: $t("patient.patName"),
    rank: patient
  },
  children: [
    {
      path: "/patient/list",
      name: "patient",
      component: () => import("@/views/patient/index.vue"),
      meta: {
        title: $t("patient.patName")
      }
    }
  ]
} satisfies RouteConfigsTable;
