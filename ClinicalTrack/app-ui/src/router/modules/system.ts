import { system } from "@/router/enums";
export default {
  path: "/system",
  redirect: "/system/user",
  meta: {
    icon: "ep:setting",
    // showLink: false,
    title: "系统管理",
    rank: system
  },
  children: [
    {
      path: "/system/user",
      name: "用户管理",
      component: () => import("@/views/system/user/index.vue"),
      meta: {
        title: "用户管理"
      }
    },
  ]
} satisfies RouteConfigsTable;
