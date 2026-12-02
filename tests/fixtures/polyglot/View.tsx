import React from 'react';
import { useUser } from './hooks';

type Props = { id: string };

export const UserCard: React.FC<Props> = ({ id }) => {
  const user = useUser(id);
  return <div>{user.name}</div>;
};

export function App() {
  return <UserCard id="1" />;
}
